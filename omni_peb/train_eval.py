"""Local multimodal dataset builder and real training/evaluation loop for OMNI-PEB."""

from __future__ import annotations

import math
import resource
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    from omni_peb.config import OmniPebConfig
    from omni_peb.modalities import NativeActionCodec
    from omni_peb.model import OmniPebModel
    from omni_peb.optim_math import (
        CosineWarmupScheduler,
        Muon,
        WSDScheduler,
        build_adamw_param_groups,
    )
    from omni_peb.syncslot import (
        DeltaTilePatcher,
        EOC_TOKEN,
        PAD_TOKEN,
        SLOT_SIZE,
        check_utf8_slot_integrity,
        decode_slots,
        encode_fixed_patch,
        encode_syncslot,
    )
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    OmniPebConfig = None  # type: ignore
    OmniPebModel = None  # type: ignore

from omni_peb.security_guards import (
    CheckpointBudget,
    CheckpointSecurityError,
    inspect_checkpoint_preflight,
    validate_model_config,
    validate_state_dict_metadata,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

MONGOLIAN_SEED_CORPUS = (
    "Сайн байна уу! OMNI-PEB нь толь бичиггүй (tokenizer-free) амьд тархитай хиймэл оюуны систем юм.\n"
    "Бүх хэл, код, дуу хоолой, зураг, видео болон үйлдлийн урсгал нь нэгдсэн Typed Slot вектор болж хувирна.\n"
    "Монгол кирилл үсгүүд UTF-8 формат дээр хоёр байтаар (0xD0, 0xD1) кодлогдоно.\n"
    "SyncSlot алгоритм нь FastCDC эргэлдэгч хэш ашиглан тэмдэгтийг хэзээ ч дундуур нь таслахгүй.\n"
    "Таамаглагч кодчилолын талбар (PEB) нь чөлөөт энергийг бууруулах замаар тэнцвэрт шилждэг.\n"
    "функц эрчим_тооцох(зөрүү: бодит64, жин: бодит64) -> бодит64 { буцаах 0.5 * зөрүү * зөрүү / жин; }\n"
    "функц main() { хувьсагч А: Тензор<бодит64, [2, 2]> = [[1.0, 2.0], [3.0, 4.0]]; хэвлэх(А); }\n"
    "Predictive equilibrium brains minimize prediction error e_l = s_l - f_l(W_l s_{l+1}).\n"
    "Three-timescale synapses combine 1.58-bit core weights, local Hebbian plasticity, and fast-weight memory.\n"
)


def peak_rss_mb() -> float:
    """Returns process peak RSS in MiB (Linux ru_maxrss is in KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(ru) / 1024.0, 2)


def get_default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_text_code_corpus(max_bytes: int = 120_000) -> Tuple[bytes, bytes]:
    """Builds a real train (85%) / val (15%) bilingual Mongolian + code byte corpus."""
    chunks: List[bytes] = []
    # Mix Mongolian bilingual seed strongly with real repo source code
    chunks.append((MONGOLIAN_SEED_CORPUS * 18).encode("utf-8"))

    candidate_globs = [
        "examples/*.mn",
        "examples/phase15/*.mn",
        "rust_core/src/syncslot.rs",
        "rust_core/src/delta_tile.rs",
        "rust_core/src/ternary.rs",
        "omni_peb/config.py",
        "omni_peb/bitnet.py",
        "omni_peb/heads.py",
    ]
    for pattern in candidate_globs:
        for path in sorted(REPO_ROOT.glob(pattern)):
            if path.is_file():
                try:
                    raw = path.read_bytes()
                    chunks.append(raw[:6000])
                except OSError:
                    continue

    full = b"\n".join(chunks)
    if len(full) > max_bytes:
        full = full[:max_bytes]
    # Split cleanly at an ASCII newline boundary for zero overlap
    split_at = int(len(full) * 0.85)
    nl = full.find(b"\n", split_at)
    if nl != -1 and nl < len(full) - 1024:
        split_at = nl + 1
    return full[:split_at], full[split_at:]


def build_synthetic_audio_batch(
    n_samples: int = 16, seq_len: int = 6, frame_samples: int = 320, sr: int = 16000, seed: int = 7
) -> torch.Tensor:
    """Synthesizes harmonic+formant 16kHz audio frames `[N, S, 320]`."""
    rng = np.random.default_rng(seed)
    t = np.arange(seq_len * frame_samples, dtype=np.float32) / float(sr)
    waves = []
    for _ in range(n_samples):
        f0 = rng.uniform(110.0, 260.0)
        f1 = f0 * rng.uniform(2.5, 4.5)
        sig = 0.5 * np.sin(2.0 * np.pi * f0 * t) + 0.3 * np.sin(2.0 * np.pi * f1 * t)
        sig += 0.03 * rng.standard_normal(t.shape).astype(np.float32)
        waves.append(sig.reshape(seq_len, frame_samples))
    return torch.from_numpy(np.stack(waves, axis=0))


def build_synthetic_screen_sequence(
    n_frames: int = 6, h: int = 64, w: int = 64, c: int = 3, seed: int = 11
) -> List[np.ndarray]:
    """Synthesizes mostly-static UI screen frames with a moving cursor/toast."""
    rng = np.random.default_rng(seed)
    base = np.full((h, w, c), 26, dtype=np.uint8)
    # Static window border
    base[4:6, 4:60, :] = 70
    base[58:60, 4:60, :] = 70
    frames: List[np.ndarray] = []
    for t in range(n_frames):
        f = base.copy()
        x0 = 8 + (t * 6) % 40
        y0 = 12 + (t * 4) % 32
        f[y0 : y0 + 6, x0 : x0 + 6, 0] = 240
        f[y0 : y0 + 6, x0 : x0 + 6, 1] = 180
        f[y0 : y0 + 6, x0 : x0 + 6, 2] = 60
        # Add negligible sub-threshold jitter
        jitter = rng.integers(0, 1, size=f.shape, dtype=np.uint8)
        frames.append(f + jitter)
    return frames


def build_synthetic_action_slots() -> np.ndarray:
    """Packs sample mouse, keyboard, PTY, and NET_FETCH binary action frames into SyncSlots."""
    pkts = [
        NativeActionCodec.pack_mouse(12, -4, 1),
        NativeActionCodec.pack_keyboard(0x1E, 1),
        NativeActionCodec.pack_pty(b"omni_ok=1\n", 0),
        NativeActionCodec.pack_net_fetch("https://example.org/docs"),
    ]
    raw = b"".join(pkts)
    return encode_syncslot(raw)


def prepare_slots(raw: bytes, mode: str) -> np.ndarray:
    if mode == "syncslot":
        return encode_syncslot(raw)
    if mode == "fixed":
        return encode_fixed_patch(raw)
    raise ValueError(f"Unknown slot mode: {mode}")


def sample_slot_batch(
    slots: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Samples `(x_slots, y_slots)` next-slot prediction batches `[B, seq_len, 12]`."""
    max_start = slots.shape[0] - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Not enough slots ({slots.shape[0]}) for seq_len={seq_len}")
    starts = rng.integers(0, max_start, size=batch_size)
    x = np.stack([slots[s : s + seq_len] for s in starts], axis=0).astype(np.int64)
    y = np.stack([slots[s + 1 : s + 1 + seq_len] for s in starts], axis=0).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def _no_grad_if_torch(fn):
    return torch.no_grad()(fn) if torch is not None else fn


@_no_grad_if_torch
def evaluate_slot_lm(
    model: OmniPebModel,
    val_slots: np.ndarray,
    batch_size: int = 4,
    seq_len: int = 24,
    n_batches: int = 6,
    device: Optional[torch.device] = None,
    k_max: int = 1,
    peb_steps: int = 2,
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    dev = device if device is not None else next(model.parameters()).device
    total_nats = 0.0
    total_raw_bytes = 0.0
    stride = max(1, (val_slots.shape[0] - seq_len - 1) // max(1, n_batches * batch_size))
    starts = list(range(0, max(1, val_slots.shape[0] - seq_len - 1), stride))[: n_batches * batch_size]

    utf8_ok = 0
    utf8_total = 0
    energies: List[float] = []

    for i in range(0, len(starts), batch_size):
        chunk = starts[i : i + batch_size]
        if not chunk:
            continue
        x = np.stack([val_slots[s : s + seq_len] for s in chunk], axis=0).astype(np.int64)
        y = np.stack([val_slots[s + 1 : s + 1 + seq_len] for s in chunk], axis=0).astype(np.int64)
        xt = torch.from_numpy(x).to(dev)
        yt = torch.from_numpy(y).to(dev)
        out = model(xt, target_slots=yt, k_max=k_max, peb_steps=peb_steps)
        valid = int((yt != PAD_TOKEN).sum().item())
        raw_b = int((yt < EOC_TOKEN).sum().item())
        total_nats += float(out["loss_ce"].item()) * valid
        total_raw_bytes += raw_b
        energies.append(out["peb_info"]["energy_final"])

        # Measure predicted UTF-8 validity per slot (up to EOC)
        preds = out["logits"].argmax(dim=-1).cpu().numpy().astype(np.uint16)
        for b in range(preds.shape[0]):
            utf8_total += 1
            raw_pred = decode_slots(preds[b])
            try:
                raw_pred.decode("utf-8")
                utf8_ok += 1
            except UnicodeDecodeError:
                pass

    if was_training:
        model.train()
    bpb = (total_nats / math.log(2.0)) / max(1.0, total_raw_bytes)
    return {
        "val_bpb": round(bpb, 4),
        "val_utf8_valid_rate": round(utf8_ok / max(1, utf8_total), 4),
        "val_peb_energy": round(float(np.mean(energies)) if energies else 0.0, 4),
    }


def train_slot_lm(
    model: OmniPebModel,
    train_slots: np.ndarray,
    val_slots: np.ndarray,
    *,
    steps: int = 120,
    batch_size: int = 4,
    seq_len: int = 24,
    lr: float = 2e-3,
    weight_decay: float = 0.05,
    optimizer_name: str = "adamw",
    schedule_name: str = "cosine",
    seed: int = 42,
    k_max: int = 1,
    peb_steps: int = 2,
    anneal_ternary: bool = False,
    device: Optional[torch.device] = None,
    log_every: int = 25,
) -> Dict:
    """Runs genuine training loop with proper WD groups, grad clip 1.0, and BPB/throughput telemetry."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = device if device is not None else get_default_device()
    model.to(dev)
    model.train()

    if optimizer_name == "muon":
        optimizer = Muon(model.parameters(), lr=lr * 5.0, adamw_lr=lr, weight_decay=weight_decay)
    else:
        groups = build_adamw_param_groups(model, lr=lr, weight_decay=weight_decay)
        optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95))

    warmup = max(2, steps // 10)
    if schedule_name == "wsd":
        stable = max(1, int(steps * 0.6))
        decay = max(1, steps - warmup - stable)
        scheduler = WSDScheduler(optimizer, warmup, stable, decay, min_lr_ratio=0.05)
    else:
        scheduler = CosineWarmupScheduler(optimizer, warmup, steps, min_lr_ratio=0.1)

    total_bytes_processed = 0
    total_slots_processed = 0
    loss_history: List[float] = []
    bpb_history: List[float] = []

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t_start = time.perf_counter()
    for step in range(steps):
        if anneal_ternary:
            # Gradual 1.58-bit annealing alpha: 0.0 -> 1.0 over first 75% of steps
            progress = min(1.0, float(step) / max(1.0, steps * 0.75))
            model.set_ternary_alpha(progress)

        x, y = sample_slot_batch(train_slots, batch_size, seq_len, rng, dev)
        optimizer.zero_grad(set_to_none=True)

        use_amp = dev.type == "cuda"
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(x, modality="text", target_slots=y, k_max=k_max, peb_steps=peb_steps)
            loss = out["loss_total"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_bytes_processed += int(out["n_raw_bytes"])
        total_slots_processed += batch_size * seq_len
        loss_history.append(round(float(out["loss_ce"].detach().item()), 4))
        bpb_history.append(round(float(out["bpb"]), 4))

        if log_every > 0 and (step == 0 or (step + 1) % log_every == 0 or step == steps - 1):
            print(
                f"  step {step + 1:3d}/{steps} | bpb={out['bpb']:.3f} | ce={out['loss_ce'].item():.3f} | "
                f"alpha={model.config.ternary_alpha:.2f} | E={out['peb_info']['energy_final']:.3f}"
            )

    elapsed = max(1e-6, time.perf_counter() - t_start)
    eval_metrics = evaluate_slot_lm(
        model, val_slots, batch_size=batch_size, seq_len=seq_len, device=dev, k_max=k_max, peb_steps=peb_steps
    )
    peak_vram = (
        round(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0), 2)
        if dev.type == "cuda"
        else 0.0
    )

    return {
        "device": str(dev),
        "steps": steps,
        "elapsed_s": round(elapsed, 2),
        "bytes_processed": total_bytes_processed,
        "slots_processed": total_slots_processed,
        "bytes_per_sec": round(total_bytes_processed / elapsed, 1),
        "slots_per_sec": round(total_slots_processed / elapsed, 1),
        "train_bpb_start": bpb_history[0],
        "train_bpb_end": round(float(np.mean(bpb_history[-5:])), 4),
        "loss_start": loss_history[0],
        "loss_end": round(float(np.mean(loss_history[-5:])), 4),
        **eval_metrics,
        "peak_rss_mb": peak_rss_mb(),
        "peak_cuda_vram_mb": peak_vram,
        "loss_curve_sample": loss_history[:: max(1, steps // 10)],
    }


def _to_plain_python(obj):
    if isinstance(obj, dict):
        return {str(k): _to_plain_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain_python(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_checkpoint(model: OmniPebModel, path: str | Path, metrics: Optional[Dict] = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": _to_plain_python(model.config.to_dict()),
            "state_dict": model.state_dict(),
            "metrics": _to_plain_python(metrics or {}),
        },
        p,
    )


def load_checkpoint(
    path: str | Path,
    device=None,
    *,
    budget: Optional[CheckpointBudget] = None,
):
    if torch is None or OmniPebConfig is None or OmniPebModel is None:
        raise RuntimeError("load_checkpoint requires optional torch dependency")
    dev = device if device is not None else get_default_device()
    target_is_cuda = getattr(dev, "type", str(dev)).startswith("cuda")
    # Strict pre-allocation inspection BEFORE calling torch.load or touching CUDA VRAM.
    inspect_checkpoint_preflight(path, budget=budget, target_is_cuda=target_is_cuda)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "config" not in ckpt or "state_dict" not in ckpt:
        raise CheckpointSecurityError("Checkpoint missing required config/state_dict keys")
    cfg_dict = validate_model_config(ckpt["config"])
    validate_state_dict_metadata(ckpt["state_dict"], budget=budget, target_is_cuda=target_is_cuda)
    cfg = OmniPebConfig(**cfg_dict)
    model = OmniPebModel(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(dev)
    return model, ckpt.get("metrics", {})
