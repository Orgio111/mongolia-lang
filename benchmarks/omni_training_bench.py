"""M4 Scientific Benchmarks:
1. Fixed-Patch (MegaByte) vs SyncSlot (FastCDC) on identical OMNI-Micro architecture & budget.
2. FP32/BF16 -> Gradual 1.58-bit Ternary Annealing (alpha: 0 -> 1, WSD schedule) + OMNI-Nano VRAM audit.
3. Backprop-free local adaptation (W_plastic + M_holo) on unseen Mongolian/code rule.
4. Multimodal Audio + Vision Delta-Tile + Rectified Flow mini-training.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from omni_peb.bitnet import BitLinear158
from omni_peb.config import OmniPebConfig
from omni_peb.model import OmniPebModel
from omni_peb.syncslot import (
    DeltaTilePatcher,
    check_utf8_slot_integrity,
    encode_syncslot,
    rust_ternary_matmul,
)
from omni_peb.train_eval import (
    build_synthetic_action_slots,
    build_synthetic_audio_batch,
    build_synthetic_screen_sequence,
    build_text_code_corpus,
    evaluate_slot_lm,
    get_default_device,
    peak_rss_mb,
    prepare_slots,
    save_checkpoint,
    train_slot_lm,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "benchmarks" / "omni_results"
CKPT_DIR = REPO_ROOT / "checkpoints"


def run_all_benchmarks(
    steps_ablation: int = 100,
    steps_anneal: int = 60,
    steps_flow: int = 30,
) -> dict:
    device = get_default_device()
    print(f"=== OMNI-PEB M4 Benchmarks (device={device}) ===")
    train_bytes, val_bytes = build_text_code_corpus()
    print(f"Corpus: train={len(train_bytes)} bytes, val={len(val_bytes)} bytes")

    train_sync = prepare_slots(train_bytes, "syncslot")
    val_sync = prepare_slots(val_bytes, "syncslot")
    train_fix = prepare_slots(train_bytes, "fixed")
    val_fix = prepare_slots(val_bytes, "fixed")
    print(
        f"Slots: SyncSlot train={len(train_sync)} val={len(val_sync)} "
        f"(utf8_intact={check_utf8_slot_integrity(val_sync)}) | "
        f"FixedPatch train={len(train_fix)} val={len(val_fix)}"
    )

    # 1. Fixed-Patch vs SyncSlot (identical OMNI-Micro params, seed, optimizer, steps)
    print("\n[1/4] Training Fixed-Patch (MegaByte) baseline...")
    torch.manual_seed(123)
    cfg_fix = OmniPebConfig.micro(use_bitnet=True)
    cfg_fix.ternary_alpha = 0.0
    model_fix = OmniPebModel(cfg_fix)
    res_fix = train_slot_lm(
        model_fix,
        train_fix,
        val_fix,
        steps=steps_ablation,
        batch_size=4,
        seq_len=16,
        lr=2.5e-3,
        optimizer_name="adamw",
        schedule_name="cosine",
        seed=123,
        k_max=1,
        peb_steps=2,
        device=device,
        log_every=25,
    )

    print("\n[1/4] Training SyncSlot (FastCDC UTF-8 safe)...")
    torch.manual_seed(123)
    cfg_sync = OmniPebConfig.micro(use_bitnet=True)
    cfg_sync.ternary_alpha = 0.0
    model_sync = OmniPebModel(cfg_sync)
    assert model_fix.count_parameters() == model_sync.count_parameters()
    res_sync = train_slot_lm(
        model_sync,
        train_sync,
        val_sync,
        steps=steps_ablation,
        batch_size=4,
        seq_len=16,
        lr=2.5e-3,
        optimizer_name="adamw",
        schedule_name="cosine",
        seed=123,
        k_max=1,
        peb_steps=2,
        device=device,
        log_every=25,
    )
    save_checkpoint(model_sync, CKPT_DIR / "omni_micro_syncslot.pt", res_sync)

    # 2. Gradual 1.58-bit Ternary Annealing (alpha: 0 -> 1 with WSD)
    print("\n[2/4] Running Gradual 1.58-bit Ternary Annealing (WSD)...")
    pre_ternary_stats = model_sync.parameter_summary()
    pre_ternary_eval = evaluate_slot_lm(
        model_sync, val_sync, batch_size=4, seq_len=16, device=device, k_max=1, peb_steps=2
    )
    res_ternary = train_slot_lm(
        model_sync,
        train_sync,
        val_sync,
        steps=steps_anneal,
        batch_size=4,
        seq_len=16,
        lr=1.5e-3,
        optimizer_name="adamw",
        schedule_name="wsd",
        seed=124,
        k_max=1,
        peb_steps=2,
        anneal_ternary=True,
        device=device,
        log_every=20,
    )
    model_sync.set_ternary_alpha(1.0)
    post_ternary_eval = evaluate_slot_lm(
        model_sync, val_sync, batch_size=4, seq_len=16, device=device, k_max=1, peb_steps=2
    )
    post_ternary_stats = model_sync.parameter_summary()

    # Verify one real annealed BitLinear158 layer against Rust AVX2 ternary matmul kernel
    sample_bitlin = next(m for m in model_sync.modules() if isinstance(m, BitLinear158))
    packed_w, gamma_w = sample_bitlin.pack_2bit()
    with torch.no_grad():
        x_probe = torch.randn(4, sample_bitlin.in_features, device=device)
        y_torch = sample_bitlin(x_probe).cpu().numpy()
        y_rust = rust_ternary_matmul(
            x_probe.cpu().numpy().astype(np.float32),
            packed_w,
            gamma_w,
            sample_bitlin.in_features,
            sample_bitlin.out_features,
        )
        rust_ternary_max_err = float(np.max(np.abs(y_torch - y_rust)))
    print(f"  Rust AVX2 ternary parity on annealed layer: max_err={rust_ternary_max_err:.2e}")
    save_checkpoint(model_sync, CKPT_DIR / "omni_micro_ternary.pt", res_ternary)

    # OMNI-Nano analytical VRAM audit (RTX 4050 <= 5 GB)
    nano_model = OmniPebModel(OmniPebConfig.nano(use_bitnet=True))
    nano_stats = nano_model.parameter_summary()
    nano_vram = nano_model.memory_audit(seq_len=1024, batch_size=1)
    del nano_model

    # 3. Backprop-free local adaptation (W_plastic + M_holo)
    print("\n[3/4] Testing backprop-free local adaptation (W_plastic + M_holo)...")
    for p in model_sync.parameters():
        p.requires_grad_(False)
    model_sync.peb_field.reset_plasticity()
    model_sync.fast_memory.reset_memory()
    novel_rule = (
        "Шинэ зохиомол дүрэм: мөнх_тоо(x) = (x * 7 + 3) % 19; "
        "функц шалгах(а) { буцаах мөнх_тоо(а); }"
    ).encode("utf-8")
    novel_slots = torch.from_numpy(encode_syncslot(novel_rule).astype(np.int64)).unsqueeze(0).to(device)
    energy_curve = model_sync.adapt_online(novel_slots, n_passes=8, eta=0.25, gamma_decay=0.005)
    energy_drop_pct = round(
        100.0 * (energy_curve[0] - energy_curve[-1]) / max(1e-8, energy_curve[0]), 2
    )
    print(f"  E(s) curve: {[round(e, 4) for e in energy_curve]} (drop={energy_drop_pct}%)")

    # Restore requires_grad for multimodal check
    for p in model_sync.parameters():
        p.requires_grad_(True)

    # 4. Multimodal Audio + Vision Delta-Tile + Action + Rectified Flow mini-training
    print("\n[4/4] Training Audio + Rectified Flow head + Delta-Tile verification...")
    audio_batch = build_synthetic_audio_batch(n_samples=8, seq_len=4, seed=7).to(device)
    frames = build_synthetic_screen_sequence(n_frames=6, h=64, w=64, c=3)
    patcher = DeltaTilePatcher(tile_size=16, eps=2.0, use_rust=True)
    recs, total_tiles = patcher.diff(frames[0], frames[1])
    action_slots = torch.from_numpy(build_synthetic_action_slots().astype(np.int64)).unsqueeze(0).to(device)
    out_act = model_sync(action_slots, modality="action", k_max=1, peb_steps=1)
    assert torch.isfinite(out_act["logits"]).all()

    opt_flow = torch.optim.AdamW(model_sync.parameters(), lr=1e-3)
    flow_losses = []
    t_mm = time.perf_counter()
    for step in range(steps_flow):
        opt_flow.zero_grad(set_to_none=True)
        out_aud = model_sync(modality="audio", audio=audio_batch[:2], return_flow=True, k_max=1, peb_steps=1)
        out_dt = model_sync(modality="video_delta", delta_tiles=(recs, 64, 64), return_flow=True, k_max=1, peb_steps=1)
        loss = out_aud["loss_flow"] + out_dt["loss_flow"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_sync.parameters(), 1.0)
        opt_flow.step()
        flow_losses.append(round(float(loss.detach().item()), 4))
    dt_mm = time.perf_counter() - t_mm
    print(f"  Flow loss: {flow_losses[0]} -> {flow_losses[-1]} in {dt_mm:.2f}s | Delta-Tile {len(recs)}/{total_tiles} tiles")

    results = {
        "device": str(device),
        "corpus": {
            "train_bytes": len(train_bytes),
            "val_bytes": len(val_bytes),
            "syncslot_train_slots": len(train_sync),
            "syncslot_val_slots": len(val_sync),
            "fixed_train_slots": len(train_fix),
            "fixed_val_slots": len(val_fix),
            "syncslot_avg_bytes": round(len(train_bytes) / len(train_sync), 2),
            "syncslot_utf8_slot_intact": check_utf8_slot_integrity(val_sync),
            "fixed_utf8_slot_intact": check_utf8_slot_integrity(val_fix),
        },
        "ablation_fixed_vs_syncslot": {
            "matched_params": model_sync.count_parameters(),
            "fixed_patch": res_fix,
            "syncslot": res_sync,
        },
        "ternary_annealing": {
            "pre_eval": pre_ternary_eval,
            "post_eval": post_ternary_eval,
            "delta_bpb": round(post_ternary_eval["val_bpb"] - pre_ternary_eval["val_bpb"], 4),
            "rust_ternary_max_err": rust_ternary_max_err,
            "anneal_run": res_ternary,
            "micro_pre_stats": pre_ternary_stats,
            "micro_post_stats": post_ternary_stats,
        },
        "omni_nano_audit": {
            "params": nano_stats,
            "rtx4050_vram_audit": nano_vram,
        },
        "backprop_free_adaptation": {
            "energy_curve": [round(e, 5) for e in energy_curve],
            "energy_drop_pct": energy_drop_pct,
            "plastic_norm": round(model_sync.peb_field.plastic_norm(), 4),
            "fast_mem_norm": round(float(model_sync.fast_memory.memory.norm().item()), 4),
        },
        "multimodal_flow_and_delta": {
            "flow_loss_start": flow_losses[0],
            "flow_loss_end": flow_losses[-1],
            "flow_steps": steps_flow,
            "elapsed_s": round(dt_mm, 2),
            "delta_tile_changed": len(recs),
            "delta_tile_total": total_tiles,
            "delta_tile_reduction_x": round(total_tiles / max(1, len(recs)), 2),
            "action_logits_finite": True,
        },
        "final_peak_rss_mb": peak_rss_mb(),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "m4_benchmark_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved M4 results to {out_path}")
    return results


if __name__ == "__main__":
    run_all_benchmarks()
