"""Benchmark SyncSlot (Rust AVX2 vs Scalar vs Python vs Fixed-Patch) and Delta-Tile compression."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from omni_peb.syncslot import (
    DeltaTilePatcher,
    check_utf8_slot_integrity,
    decode_slots,
    encode_fixed_patch,
    encode_syncslot,
    has_avx2,
    has_rust_core,
)


def build_corpus(target_bytes: int = 2 * 1024 * 1024) -> bytes:
    seed = (
        "Сайн байна уу, OMNI-PEB! Монгол кирилл болон Англи код хосолсон бенчмарк.\n"
        "функц бодох(жин: Тензор<бодит64, [2, 2]>) -> бодит64 { буцаах 1.0; }\n"
        "fn settle(e: f64, sigma: f64) -> f64 { 0.5 * (e * e) / (sigma * sigma) }\n"
        "🚀🧠✨ Zero-tokenizer FastCDC UTF-8 safe SyncSlot M=12!\n"
    ).encode("utf-8")
    reps = (target_bytes // len(seed)) + 1
    return (seed * reps)[:target_bytes]


def run_benchmark() -> dict:
    corpus = build_corpus(2 * 1024 * 1024)
    mb = len(corpus) / (1024.0 * 1024.0)

    # Rust AVX2
    iters = 5
    t0 = time.perf_counter()
    for _ in range(iters):
        s_avx = encode_syncslot(corpus, use_rust=True, use_avx2=True)
    dt_avx = time.perf_counter() - t0

    # Rust Scalar
    t1 = time.perf_counter()
    for _ in range(iters):
        s_sc = encode_syncslot(corpus, use_rust=True, use_avx2=False)
    dt_sc = time.perf_counter() - t1

    # Rust Fixed-Patch
    t2 = time.perf_counter()
    for _ in range(iters):
        s_fix = encode_fixed_patch(corpus, use_rust=True)
    dt_fix = time.perf_counter() - t2

    # Python fallback (on 256 KiB slice for speed)
    small = corpus[: 256 * 1024]
    t3 = time.perf_counter()
    s_py = encode_syncslot(small, use_rust=False)
    dt_py = time.perf_counter() - t3

    assert np.array_equal(s_avx, s_sc)
    assert decode_slots(s_avx) == corpus
    assert check_utf8_slot_integrity(s_avx)
    assert decode_slots(s_py) == small

    # Delta-Tile 1080p-like screen test (640x360x3)
    h, w, c, ts = 360, 640, 3, 16
    prev = np.full((h, w, c), 24, dtype=np.uint8)
    curr = prev.copy()
    curr[100:124, 200:248, :] = 230  # small UI toast / cursor change
    patcher = DeltaTilePatcher(tile_size=ts, eps=2.0, use_rust=True)
    t4 = time.perf_counter()
    for _ in range(20):
        recs, total_tiles = patcher.diff(prev, curr)
    dt_delta = (time.perf_counter() - t4) / 20.0

    results = {
        "has_rust_core": has_rust_core(),
        "has_avx2": has_avx2(),
        "corpus_bytes": len(corpus),
        "syncslot_avx2_mb_s": round((mb * iters) / dt_avx, 2),
        "syncslot_scalar_mb_s": round((mb * iters) / dt_sc, 2),
        "fixed_patch_mb_s": round((mb * iters) / dt_fix, 2),
        "syncslot_python_mb_s": round((len(small) / (1024.0 * 1024.0)) / dt_py, 2),
        "syncslot_num_slots": int(s_avx.shape[0]),
        "syncslot_avg_bytes_per_slot": round(len(corpus) / s_avx.shape[0], 2),
        "fixed_patch_num_slots": int(s_fix.shape[0]),
        "utf8_integrity": True,
        "roundtrip_exact": True,
        "delta_tile_total": int(total_tiles),
        "delta_tile_changed": len(recs),
        "delta_tile_reduction_x": round(total_tiles / max(1, len(recs)), 2),
        "delta_tile_frame_ms": round(dt_delta * 1000.0, 3),
    }

    out_dir = Path(__file__).resolve().parent / "omni_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "m1_syncslot_bench.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_benchmark()
