"""Stdlib-only security guards for OMNI-PEB checkpoints, training datasets, and inference.

Implements VXNQR-MN-034 Phase 2 controls (VXN-103, VXN-089, VXN-098, C03, C04):
- Pre-allocation checkpoint inspection (zip bomb, pickle opcode allowlist via `pickletools`,
  file/RAM/VRAM budgets calibrated for RTX 4050 6 GB VRAM / 16 GB RAM).
- Strict model config allowlist and post-load tensor metadata + NaN/Inf validation.
- Dataset provenance hashing, train/val split isolation verification, poisoning guards,
  reproducible config validation, and signed/hashed artifact manifests.
- Inference resource guard (seq len, batch size, KV cache, VRAM, timeout, concurrency,
  CPU thread cap, OOM recovery, request isolation).
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import math
import pickletools
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


class CheckpointSecurityError(ValueError):
    """Raised when a checkpoint fails pre-allocation or post-load security checks."""


class TrainingIntegrityError(ValueError):
    """Raised when dataset provenance, split isolation, or training config fails."""


class InferenceBudgetError(RuntimeError):
    """Raised when an inference request violates resource or concurrency budgets."""


_ALLOWED_PICKLE_GLOBALS: Set[Tuple[str, str]] = {
    ("collections", "OrderedDict"),
    ("_codecs", "encode"),
    ("builtins", "set"),
    ("builtins", "slice"),
    ("builtins", "getattr"),
    ("torch", "FloatStorage"),
    ("torch", "DoubleStorage"),
    ("torch", "HalfStorage"),
    ("torch", "BFloat16Storage"),
    ("torch", "ByteStorage"),
    ("torch", "CharStorage"),
    ("torch", "ShortStorage"),
    ("torch", "IntStorage"),
    ("torch", "LongStorage"),
    ("torch", "BoolStorage"),
    ("torch.storage", "_load_from_bytes"),
    ("torch._utils", "_rebuild_tensor"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch", "Size"),
}

_ALLOWED_CONFIG_KEYS: Set[str] = {
    "d_model",
    "n_layers",
    "n_heads",
    "n_kv_heads",
    "d_ff",
    "vocab_size",
    "slot_size",
    "max_seq",
    "dropout",
    "peb_steps",
    "peb_lr",
    "ternary_alpha",
    "use_ternary",
    "head_dim",
    "audio_frame",
    "tile_size",
    "seed",
    "eps",
    "norm_eps",
}


@dataclass(frozen=True)
class CheckpointBudget:
    """Calibrated budgets for RTX 4050 (<= 5.0 GB VRAM) / 16 GB host RAM."""

    max_file_bytes: int = 2 * 1024 * 1024 * 1024
    max_uncompressed_bytes: int = 4 * 1024 * 1024 * 1024
    max_zip_entries: int = 8192
    max_tensors: int = 4096
    max_rank: int = 6
    max_dim_size: int = 1_000_000
    max_total_params: int = 1_000_000_000
    max_cpu_ram_bytes: int = 8 * 1024 * 1024 * 1024
    max_gpu_vram_bytes: int = 5 * 1024 * 1024 * 1024
    allowed_dtypes: Set[str] = field(
        default_factory=lambda: {
            "float32",
            "float16",
            "bfloat16",
            "int8",
            "uint8",
            "int32",
            "int64",
            "bool",
        }
    )


def _scan_pickle_bytes(data: bytes) -> None:
    """Statically scan pickle bytecode using pickletools without executing anything."""
    stack: List[Any] = []
    try:
        for opcode, arg, _ in pickletools.genops(io.BytesIO(data)):
            name = opcode.name
            if name in ("INST", "OBJ", "NEWOBJ", "NEWOBJ_EX"):
                # Allowlist only safe reconstruction via known GLOBAL/STACK_GLOBAL.
                if name == "INST":
                    raise CheckpointSecurityError(f"Disallowed pickle opcode: {name} ({arg!r})")
            if name == "GLOBAL":
                if not isinstance(arg, str) or " " not in arg:
                    raise CheckpointSecurityError(f"Malformed GLOBAL opcode: {arg!r}")
                mod, attr = arg.split(" ", 1)
                if (mod, attr) not in _ALLOWED_PICKLE_GLOBALS:
                    raise CheckpointSecurityError(
                        f"Disallowed pickle global {mod}.{attr} rejected before load"
                    )
            elif name == "STACK_GLOBAL":
                if len(stack) >= 2 and isinstance(stack[-2], str) and isinstance(stack[-1], str):
                    mod, attr = stack[-2], stack[-1]
                    if (mod, attr) not in _ALLOWED_PICKLE_GLOBALS:
                        raise CheckpointSecurityError(
                            f"Disallowed pickle STACK_GLOBAL {mod}.{attr} rejected before load"
                        )
            elif name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
                stack.append(arg)
                if len(stack) > 16:
                    stack.pop(0)
            elif name in ("REDUCE", "BUILD", "POP", "TUPLE", "TUPLE1", "TUPLE2", "TUPLE3"):
                # Keep stack heuristic bounded.
                pass
    except CheckpointSecurityError:
        raise
    except Exception as exc:
        raise CheckpointSecurityError(f"Corrupted or truncated pickle stream: {exc}") from exc


def inspect_checkpoint_preflight(
    path: str | Path,
    budget: Optional[CheckpointBudget] = None,
    *,
    target_is_cuda: bool = False,
) -> Dict[str, Any]:
    """Inspect a checkpoint file strictly BEFORE torch.load or any GPU allocation."""
    b = budget or CheckpointBudget()
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise CheckpointSecurityError(f"Checkpoint path missing or not a regular file: {p}")
    size = p.stat().st_size
    if size <= 0:
        raise CheckpointSecurityError("Checkpoint file is empty")
    if size > b.max_file_bytes:
        raise CheckpointSecurityError(
            f"Checkpoint size {size} exceeds max_file_bytes {b.max_file_bytes}"
        )
    if target_is_cuda and size > b.max_gpu_vram_bytes:
        raise CheckpointSecurityError(
            f"Checkpoint size {size} exceeds max_gpu_vram_bytes {b.max_gpu_vram_bytes}"
        )

    raw_head = p.read_bytes()[:4]
    if raw_head[:4] == b"MNMF":
        return {"format": "mnmf", "file_bytes": size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}

    # PyTorch ZIP-based checkpoint
    if zipfile.is_zipfile(p):
        try:
            with zipfile.ZipFile(p, "r") as zf:
                infos = zf.infolist()
                if len(infos) > b.max_zip_entries:
                    raise CheckpointSecurityError(
                        f"Checkpoint archive entry count {len(infos)} exceeds {b.max_zip_entries}"
                    )
                total_uncompressed = 0
                pickle_found = False
                for info in infos:
                    if info.file_size < 0:
                        raise CheckpointSecurityError("Negative zip entry size")
                    total_uncompressed += info.file_size
                    if total_uncompressed > b.max_uncompressed_bytes:
                        raise CheckpointSecurityError(
                            f"Checkpoint uncompressed size {total_uncompressed} exceeds budget {b.max_uncompressed_bytes}"
                        )
                    if target_is_cuda and total_uncompressed > b.max_gpu_vram_bytes:
                        raise CheckpointSecurityError(
                            f"Checkpoint uncompressed size {total_uncompressed} exceeds GPU VRAM budget {b.max_gpu_vram_bytes}"
                        )
                    if info.filename.endswith("data.pkl") or info.filename.endswith(".pkl"):
                        pickle_found = True
                        if info.file_size > 64 * 1024 * 1024:
                            raise CheckpointSecurityError("Pickle metadata member exceeds 64 MiB")
                        _scan_pickle_bytes(zf.read(info))
                if not pickle_found:
                    raise CheckpointSecurityError("ZIP checkpoint missing data.pkl metadata")
                return {
                    "format": "torch_zip",
                    "file_bytes": size,
                    "uncompressed_bytes": total_uncompressed,
                    "entries": len(infos),
                }
        except CheckpointSecurityError:
            raise
        except Exception as exc:
            raise CheckpointSecurityError(f"Corrupted ZIP checkpoint: {exc}") from exc

    # Raw pickle stream fallback scan (must still pass strict opcode allowlist).
    if raw_head[:1] == b"\x80":
        _scan_pickle_bytes(p.read_bytes())
        return {"format": "pickle", "file_bytes": size}

    raise CheckpointSecurityError("Unrecognized or corrupted checkpoint format")


def validate_model_config(
    cfg: Any,
    allowed_keys: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Validate deserialized model config against strict allowlist and safe bounds."""
    if not isinstance(cfg, dict):
        raise CheckpointSecurityError("Checkpoint config must be a dict")
    allow = allowed_keys if allowed_keys is not None else _ALLOWED_CONFIG_KEYS
    unknown = set(cfg.keys()) - allow
    if unknown:
        raise CheckpointSecurityError(f"Disallowed config keys: {sorted(unknown)}")
    for k, v in cfg.items():
        if isinstance(v, bool):
            continue
        if k in ("d_model", "d_ff", "vocab_size", "max_seq", "slot_size"):
            if not isinstance(v, int) or v <= 0 or v > 1_000_000:
                raise CheckpointSecurityError(f"Config {k}={v!r} out of safe bounds")
        if k in ("n_layers", "n_heads", "n_kv_heads", "peb_steps"):
            if not isinstance(v, int) or v <= 0 or v > 256:
                raise CheckpointSecurityError(f"Config {k}={v!r} out of safe bounds")
        if isinstance(v, float) and not math.isfinite(v):
            raise CheckpointSecurityError(f"Config {k} is non-finite")
    return cfg


def validate_state_dict_metadata(
    state_dict: Dict[str, Any],
    budget: Optional[CheckpointBudget] = None,
    *,
    target_is_cuda: bool = False,
) -> Dict[str, int]:
    """Validate tensor count, rank, dimensions, dtypes, byte budgets, and NaN/Inf freedom."""
    b = budget or CheckpointBudget()
    if not isinstance(state_dict, dict):
        raise CheckpointSecurityError("Checkpoint state_dict must be a dict")
    if len(state_dict) > b.max_tensors:
        raise CheckpointSecurityError(
            f"Tensor count {len(state_dict)} exceeds max_tensors {b.max_tensors}"
        )
    total_params = 0
    total_bytes = 0
    for name, tensor in state_dict.items():
        if not isinstance(name, str) or not name:
            raise CheckpointSecurityError("Invalid tensor name in state_dict")
        shape = tuple(int(d) for d in getattr(tensor, "shape", ()))
        if len(shape) > b.max_rank:
            raise CheckpointSecurityError(f"Tensor {name} rank {len(shape)} > {b.max_rank}")
        numel = 1
        for d in shape:
            if d < 0 or d > b.max_dim_size:
                raise CheckpointSecurityError(
                    f"Tensor {name} dimension {d} outside [0, {b.max_dim_size}]"
                )
            numel *= d
        dtype_raw = str(getattr(tensor, "dtype", "")).replace("torch.", "").lower()
        if dtype_raw not in b.allowed_dtypes:
            raise CheckpointSecurityError(f"Tensor {name} has disallowed dtype {dtype_raw!r}")
        elem_size = int(getattr(tensor, "element_size", lambda: 4)())
        nbytes = numel * elem_size
        total_params += numel
        total_bytes += nbytes
        if total_params > b.max_total_params:
            raise CheckpointSecurityError(
                f"Total params {total_params} exceeds {b.max_total_params}"
            )
        if total_bytes > b.max_cpu_ram_bytes:
            raise CheckpointSecurityError(
                f"Total tensor bytes {total_bytes} exceeds CPU RAM budget {b.max_cpu_ram_bytes}"
            )
        if target_is_cuda and total_bytes > b.max_gpu_vram_bytes:
            raise CheckpointSecurityError(
                f"Total tensor bytes {total_bytes} exceeds GPU VRAM budget {b.max_gpu_vram_bytes}"
            )
        # Validate finiteness on floating tensors (works for real torch.Tensor and test doubles).
        if dtype_raw in ("float32", "float16", "bfloat16"):
            isfinite_fn = getattr(tensor, "isfinite", None)
            if callable(isfinite_fn):
                if not bool(isfinite_fn().all()):
                    raise CheckpointSecurityError(f"Tensor {name} contains NaN or Inf")
            elif isinstance(tensor, (list, tuple)):
                for val in tensor:
                    if isinstance(val, float) and not math.isfinite(val):
                        raise CheckpointSecurityError(f"Tensor {name} contains NaN or Inf")
    return {"tensors": len(state_dict), "total_params": total_params, "total_bytes": total_bytes}


def validate_training_config(
    *,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    weight_decay: float,
    seed: int,
) -> None:
    if not (isinstance(steps, int) and 1 <= steps <= 10_000_000):
        raise TrainingIntegrityError(f"Invalid steps: {steps}")
    if not (isinstance(batch_size, int) and 1 <= batch_size <= 4096):
        raise TrainingIntegrityError(f"Invalid batch_size: {batch_size}")
    if not (isinstance(seq_len, int) and 1 <= seq_len <= 131072):
        raise TrainingIntegrityError(f"Invalid seq_len: {seq_len}")
    if not (math.isfinite(lr) and 0.0 < lr <= 1.0):
        raise TrainingIntegrityError(f"Invalid lr: {lr}")
    if not (math.isfinite(weight_decay) and 0.0 <= weight_decay <= 10.0):
        raise TrainingIntegrityError(f"Invalid weight_decay: {weight_decay}")
    if not isinstance(seed, int):
        raise TrainingIntegrityError("Seed must be an integer")


def build_dataset_manifest(
    train_bytes: bytes,
    val_bytes: bytes,
    *,
    seed: int,
    source_id: str = "local",
    chunk_size: int = 128,
) -> Dict[str, Any]:
    """Hash train/val splits, verify disjointness, and guard against malformed/poisoned floods."""
    if not train_bytes or not val_bytes:
        raise TrainingIntegrityError("Train and validation splits must be non-empty")
    # Basic poisoning check: excessive NUL density (> 25%) or identical splits.
    nul_ratio = train_bytes.count(0) / len(train_bytes)
    if nul_ratio > 0.25:
        raise TrainingIntegrityError(f"Malformed/poisoned training data: NUL ratio {nul_ratio:.2%}")
    train_sha = hashlib.sha256(train_bytes).hexdigest()
    val_sha = hashlib.sha256(val_bytes).hexdigest()
    if train_sha == val_sha:
        raise TrainingIntegrityError("Train and validation splits are identical (data leakage)")
    # Verify non-overlapping chunks when corpus is large enough.
    if chunk_size > 0 and len(train_bytes) >= chunk_size and len(val_bytes) >= chunk_size:
        train_chunks = {
            hashlib.sha256(train_bytes[i : i + chunk_size]).digest()
            for i in range(0, len(train_bytes) - chunk_size + 1, chunk_size)
        }
        val_chunks = {
            hashlib.sha256(val_bytes[i : i + chunk_size]).digest()
            for i in range(0, len(val_bytes) - chunk_size + 1, chunk_size)
        }
        overlap = train_chunks & val_chunks
        if overlap:
            raise TrainingIntegrityError(
                f"Train/val split leakage detected: {len(overlap)} overlapping chunks"
            )
    return {
        "schema": "omni_peb.dataset_manifest.v1",
        "source_id": source_id,
        "seed": seed,
        "train_bytes": len(train_bytes),
        "val_bytes": len(val_bytes),
        "train_sha256": train_sha,
        "val_sha256": val_sha,
    }


def sign_artifact_manifest(manifest: Dict[str, Any], key: bytes) -> Dict[str, Any]:
    """Attach canonical HMAC-SHA256 signature to a model/dataset artifact manifest."""
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sig = hmac.new(key, canonical, hashlib.sha256).hexdigest()
    return {"manifest": manifest, "sha256": hashlib.sha256(canonical).hexdigest(), "hmac_sha256": sig}


def verify_artifact_manifest(signed: Dict[str, Any], key: bytes) -> bool:
    manifest = signed.get("manifest")
    sig = signed.get("hmac_sha256", "")
    digest = signed.get("sha256", "")
    if not isinstance(manifest, dict) or not isinstance(sig, str) or not isinstance(digest, str):
        return False
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    expected_sha = hashlib.sha256(canonical).hexdigest()
    expected_sig = hmac.new(key, canonical, hashlib.sha256).hexdigest()
    return hmac.compare_digest(digest, expected_sha) and hmac.compare_digest(sig, expected_sig)


@dataclass
class InferenceLimits:
    """Resource caps for inference serving (RTX 4050 5.0 GB VRAM ceiling)."""

    max_seq_len: int = 4096
    max_batch_size: int = 16
    max_kv_cache_bytes: int = 1024 * 1024 * 1024
    max_tensor_alloc_bytes: int = 2 * 1024 * 1024 * 1024
    max_gpu_vram_bytes: int = 5 * 1024 * 1024 * 1024
    max_cpu_threads: int = 4
    max_concurrent_requests: int = 4
    timeout_s: float = 10.0


class InferenceResourceGuard:
    """Enforces concurrency, memory, timeout, isolation, and OOM recovery on inference calls."""

    def __init__(self, limits: Optional[InferenceLimits] = None):
        self.limits = limits or InferenceLimits()
        self._sem = threading.BoundedSemaphore(self.limits.max_concurrent_requests)
        self._lock = threading.Lock()
        self.active_requests = 0
        self.oom_recoveries = 0

    def validate_request(
        self,
        *,
        seq_len: int,
        batch_size: int,
        kv_cache_bytes: int = 0,
        tensor_alloc_bytes: int = 0,
        vram_bytes: int = 0,
        cpu_threads: int = 1,
    ) -> None:
        if seq_len <= 0 or seq_len > self.limits.max_seq_len:
            raise InferenceBudgetError(f"seq_len {seq_len} outside [1, {self.limits.max_seq_len}]")
        if batch_size <= 0 or batch_size > self.limits.max_batch_size:
            raise InferenceBudgetError(
                f"batch_size {batch_size} outside [1, {self.limits.max_batch_size}]"
            )
        if kv_cache_bytes < 0 or kv_cache_bytes > self.limits.max_kv_cache_bytes:
            raise InferenceBudgetError(
                f"kv_cache_bytes {kv_cache_bytes} exceeds {self.limits.max_kv_cache_bytes}"
            )
        if tensor_alloc_bytes < 0 or tensor_alloc_bytes > self.limits.max_tensor_alloc_bytes:
            raise InferenceBudgetError(
                f"tensor_alloc_bytes {tensor_alloc_bytes} exceeds {self.limits.max_tensor_alloc_bytes}"
            )
        if vram_bytes < 0 or vram_bytes > self.limits.max_gpu_vram_bytes:
            raise InferenceBudgetError(
                f"vram_bytes {vram_bytes} exceeds {self.limits.max_gpu_vram_bytes}"
            )
        if cpu_threads <= 0 or cpu_threads > self.limits.max_cpu_threads:
            raise InferenceBudgetError(
                f"cpu_threads {cpu_threads} outside [1, {self.limits.max_cpu_threads}]"
            )

    def execute_isolated(
        self,
        fn: Callable[[Dict[str, Any]], Any],
        *,
        seq_len: int,
        batch_size: int,
        kv_cache_bytes: int = 0,
        tensor_alloc_bytes: int = 0,
        vram_bytes: int = 0,
        cpu_threads: int = 1,
    ) -> Any:
        self.validate_request(
            seq_len=seq_len,
            batch_size=batch_size,
            kv_cache_bytes=kv_cache_bytes,
            tensor_alloc_bytes=tensor_alloc_bytes,
            vram_bytes=vram_bytes,
            cpu_threads=cpu_threads,
        )
        if not self._sem.acquire(timeout=min(1.0, self.limits.timeout_s)):
            raise InferenceBudgetError("Max concurrent inference requests exceeded")
        # Isolated per-request state dict.
        request_ctx: Dict[str, Any] = {"cancelled": threading.Event(), "started": time.monotonic()}
        result_box: List[Any] = []
        err_box: List[BaseException] = []

        def _worker() -> None:
            try:
                result_box.append(fn(request_ctx))
            except BaseException as exc:  # pragma: no cover - captured cleanly below
                err_box.append(exc)

        try:
            with self._lock:
                self.active_requests += 1
            t = threading.Thread(target=_worker, daemon=True)
            t.start()
            t.join(timeout=self.limits.timeout_s)
            if t.is_alive():
                request_ctx["cancelled"].set()
                raise InferenceBudgetError(f"Inference timed out after {self.limits.timeout_s}s")
            if err_box:
                exc = err_box[0]
                if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
                    with self._lock:
                        self.oom_recoveries += 1
                    raise InferenceBudgetError(f"OOM recovered safely: {exc}") from exc
                raise exc
            return result_box[0] if result_box else None
        finally:
            request_ctx.clear()
            with self._lock:
                self.active_requests -= 1
            self._sem.release()
