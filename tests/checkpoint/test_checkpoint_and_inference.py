"""Checkpoint preflight safety, weights_only=True, training integrity, and inference guard tests
(VXN-089, VXN-098, VXN-103, C03, C04).
"""
from __future__ import annotations

import io
import os
import pickle
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from omni_peb import train_eval
from omni_peb.security_guards import (
    CheckpointBudget,
    CheckpointSecurityError,
    InferenceBudgetError,
    InferenceLimits,
    InferenceResourceGuard,
    TrainingIntegrityError,
    build_dataset_manifest,
    inspect_checkpoint_preflight,
    sign_artifact_manifest,
    validate_model_config,
    validate_state_dict_metadata,
    validate_training_config,
    verify_artifact_manifest,
)


class _FakeBoolAll:
    def __init__(self, ok: bool) -> None:
        self._ok = ok

    def all(self) -> bool:
        return self._ok


class _FakeTensor:
    def __init__(self, shape, dtype="float32", elem_size=4, finite=True) -> None:
        self.shape = tuple(shape)
        self.dtype = f"torch.{dtype}"
        self._elem_size = elem_size
        self._finite = finite

    def element_size(self) -> int:
        return self._elem_size

    def isfinite(self):
        return _FakeBoolAll(self._finite)


class _EvilReduce:
    def __reduce__(self):
        return (os.system, ("echo PWNED",))


def _make_zip_ckpt(path: Path, pkl_bytes: bytes) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("archive/data.pkl", pkl_bytes)


class TestCheckpointAndInference(unittest.TestCase):
    def test_weights_only_true_enforced_in_source(self) -> None:
        src = (ROOT / "omni_peb" / "train_eval.py").read_text(encoding="utf-8")
        self.assertIn("weights_only=True", src)
        self.assertIn('map_location="cpu"', src)
        self.assertIn("inspect_checkpoint_preflight(", src)
        self.assertIn("validate_state_dict_metadata(", src)

        # Runtime mock proves torch.load is NOT called if preflight fails, and IS called with
        # weights_only=True + CPU-first map_location when preflight succeeds.
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "evil.pt"
            _make_zip_ckpt(bad, pickle.dumps(_EvilReduce()))
            fake_torch = mock.MagicMock()
            with mock.patch.object(train_eval, "torch", fake_torch), mock.patch.object(
                train_eval, "OmniPebConfig", dict
            ), mock.patch.object(train_eval, "OmniPebModel", mock.MagicMock()):
                with self.assertRaises(CheckpointSecurityError):
                    train_eval.load_checkpoint(bad, device="cuda")
                fake_torch.load.assert_not_called()

            safe_pkl = pickle.dumps({"ok": 1})
            good = Path(td) / "safe.pt"
            _make_zip_ckpt(good, safe_pkl)
            fake_torch.load.return_value = {
                "config": {"d_model": 32, "n_layers": 2},
                "state_dict": {"w": _FakeTensor((4, 4))},
            }
            fake_model = mock.MagicMock()
            fake_model.to.return_value = fake_model
            with mock.patch.object(train_eval, "torch", fake_torch), mock.patch.object(
                train_eval, "OmniPebConfig", lambda **kw: kw
            ), mock.patch.object(train_eval, "OmniPebModel", lambda _cfg: fake_model):
                train_eval.load_checkpoint(good, device="cuda")
                fake_torch.load.assert_called_once()
                _, kwargs = fake_torch.load.call_args
                self.assertIs(kwargs.get("weights_only"), True)
                self.assertEqual(kwargs.get("map_location"), "cpu")

    def test_pickle_gadget_rejected_before_load(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "gadget.pt"
            _make_zip_ckpt(p, pickle.dumps(_EvilReduce()))
            with self.assertRaises(CheckpointSecurityError):
                inspect_checkpoint_preflight(p, target_is_cuda=True)

    def test_oversized_file_and_zip_bomb_rejected_before_gpu_alloc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "big.pt"
            _make_zip_ckpt(p, pickle.dumps({"a": 1}))
            tiny_budget = CheckpointBudget(max_file_bytes=10)
            with self.assertRaises(CheckpointSecurityError):
                inspect_checkpoint_preflight(p, budget=tiny_budget)

            bomb = Path(td) / "bomb.pt"
            with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("archive/data.pkl", pickle.dumps({"a": 1}))
                zf.writestr("archive/blob", b"\x00" * (2 * 1024 * 1024))
            bomb_budget = CheckpointBudget(max_uncompressed_bytes=512 * 1024)
            with self.assertRaises(CheckpointSecurityError):
                inspect_checkpoint_preflight(bomb, budget=bomb_budget)

    def test_invalid_dtype_nan_inf_and_bad_config_rejected(self) -> None:
        with self.assertRaises(CheckpointSecurityError):
            validate_model_config({"d_model": 64, "evil_exec": "rm -rf /"})
        with self.assertRaises(CheckpointSecurityError):
            validate_model_config({"d_model": 0})
        with self.assertRaises(CheckpointSecurityError):
            validate_state_dict_metadata({"w": _FakeTensor((2, 2), dtype="object")})
        with self.assertRaises(CheckpointSecurityError):
            validate_state_dict_metadata({"w": _FakeTensor((2, 2), finite=False)})
        with self.assertRaises(CheckpointSecurityError):
            validate_state_dict_metadata({"w": _FakeTensor((2, 2, 2, 2, 2, 2, 2))})

    def test_vram_and_ram_budget_enforced(self) -> None:
        budget = CheckpointBudget(max_gpu_vram_bytes=1024, max_cpu_ram_bytes=2048)
        with self.assertRaises(CheckpointSecurityError):
            validate_state_dict_metadata(
                {"big": _FakeTensor((512,), dtype="float32", elem_size=4)},
                budget=budget,
                target_is_cuda=True,
            )
        with self.assertRaises(CheckpointSecurityError):
            validate_state_dict_metadata(
                {"huge": _FakeTensor((1024,), dtype="float32", elem_size=4)},
                budget=budget,
                target_is_cuda=False,
            )

    def test_corrupted_truncated_checkpoint_safe_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            empty = Path(td) / "empty.pt"
            empty.write_bytes(b"")
            with self.assertRaises(CheckpointSecurityError):
                inspect_checkpoint_preflight(empty)
            bad = Path(td) / "trunc.pt"
            bad.write_bytes(b"\x80\x04\x95\x10")
            with self.assertRaises(CheckpointSecurityError):
                inspect_checkpoint_preflight(bad)
            junk = Path(td) / "junk.pt"
            junk.write_bytes(b"not a checkpoint at all")
            with self.assertRaises(CheckpointSecurityError):
                inspect_checkpoint_preflight(junk)

    def test_dataset_provenance_split_isolation_and_poisoning_guard(self) -> None:
        validate_training_config(steps=10, batch_size=2, seq_len=16, lr=1e-3, weight_decay=0.01, seed=42)
        with self.assertRaises(TrainingIntegrityError):
            validate_training_config(steps=0, batch_size=2, seq_len=16, lr=1e-3, weight_decay=0.01, seed=42)
        with self.assertRaises(TrainingIntegrityError):
            build_dataset_manifest(b"same" * 50, b"same" * 50, seed=1)
        with self.assertRaises(TrainingIntegrityError):
            build_dataset_manifest(b"\x00" * 500, b"valid" * 50, seed=1)
        train = (b"mongolia-lang train line " * 40)
        val = (b"validation distinct data " * 40)
        m = build_dataset_manifest(train, val, seed=42, source_id="unit")
        key = b"k" * 32
        signed = sign_artifact_manifest(m, key)
        self.assertTrue(verify_artifact_manifest(signed, key))
        signed_bad = {**signed, "manifest": {**m, "seed": 99}}
        self.assertFalse(verify_artifact_manifest(signed_bad, key))

    def test_inference_resource_guard_limits_concurrency_timeout_oom_recovery(self) -> None:
        guard = InferenceResourceGuard(
            InferenceLimits(
                max_seq_len=64,
                max_batch_size=4,
                max_kv_cache_bytes=1024,
                max_gpu_vram_bytes=4096,
                max_concurrent_requests=1,
                timeout_s=0.25,
            )
        )
        with self.assertRaises(InferenceBudgetError):
            guard.validate_request(seq_len=128, batch_size=1)
        with self.assertRaises(InferenceBudgetError):
            guard.validate_request(seq_len=8, batch_size=8)
        with self.assertRaises(InferenceBudgetError):
            guard.validate_request(seq_len=8, batch_size=1, kv_cache_bytes=2048)
        with self.assertRaises(InferenceBudgetError):
            guard.validate_request(seq_len=8, batch_size=1, vram_bytes=8192)

        def _oom(_ctx):
            raise MemoryError("CUDA out of memory")

        with self.assertRaises(InferenceBudgetError):
            guard.execute_isolated(_oom, seq_len=8, batch_size=1)
        self.assertEqual(guard.oom_recoveries, 1)
        self.assertEqual(guard.active_requests, 0)

        def _slow(ctx):
            ctx["cancelled"].wait(timeout=2.0)

        with self.assertRaises(InferenceBudgetError):
            guard.execute_isolated(_slow, seq_len=8, batch_size=1)
        self.assertEqual(guard.active_requests, 0)

        # Clean reuse after OOM and timeout.
        res = guard.execute_isolated(lambda _ctx: "ok", seq_len=8, batch_size=1)
        self.assertEqual(res, "ok")


if __name__ == "__main__":
    unittest.main()
