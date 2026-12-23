"""Unified OMNI-PEB CLI (`python3 -m omni_peb.cli <train|bench|chat|imagine|agent|sleep>`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from mn_dsl.parser import load_mn_config
from omni_peb.agent_runtime import ModalityID, OmniAgentRuntime, TaggedPayload
from omni_peb.config import OmniPebConfig
from omni_peb.model import OmniPebModel
from omni_peb.sleep_learner import (
    HomeostaticHeartbeat,
    RegressionRollbackGate,
    ReplayBuffer,
    SleepConsolidator,
    make_memory_item,
)
from omni_peb.syncslot import encode_syncslot
from omni_peb.train_eval import (
    build_text_code_corpus,
    get_default_device,
    load_checkpoint,
    prepare_slots,
    save_checkpoint,
    train_slot_lm,
)
from omni_peb.vsa_imagination import ExecutableImagination

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = REPO_ROOT / "checkpoints" / "omni_micro_ternary.pt"


def _load_or_init_model(
    ckpt_path: Optional[str],
    mn_config: Optional[str],
    preset: str = "micro",
) -> OmniPebModel:
    dev = get_default_device()
    if mn_config:
        _, cfg = load_mn_config(mn_config)
        return OmniPebModel(cfg).to(dev)
    if ckpt_path and Path(ckpt_path).exists():
        model, _ = load_checkpoint(ckpt_path, device=dev)
        return model
    cfg = OmniPebConfig.nano() if preset == "nano" else OmniPebConfig.micro()
    return OmniPebModel(cfg).to(dev)


def cmd_train(args: argparse.Namespace) -> int:
    model = _load_or_init_model(None, args.mn_config, preset=args.preset)
    train_b, val_b = build_text_code_corpus()
    train_s = prepare_slots(train_b, args.mode)
    val_s = prepare_slots(val_b, args.mode)
    metrics = train_slot_lm(
        model,
        train_s,
        val_s,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        optimizer_name=args.optimizer,
        schedule_name=args.schedule,
        anneal_ternary=args.ternary,
        k_max=1,
        peb_steps=2,
        log_every=max(1, args.steps // 5),
    )
    if args.out:
        save_checkpoint(model, args.out, metrics)
    print(json.dumps({"status": "ok", "config": model.config.name, "params": model.count_parameters(), **metrics}, indent=2))
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    import tempfile
    from benchmarks import omni_training_bench as tb
    from benchmarks.omni_syncslot_bench import run_benchmark as run_sync_bench

    sync_res = run_sync_bench()
    if args.quick:
        orig_res, orig_ckpt = tb.RESULTS_DIR, tb.CKPT_DIR
        try:
            with tempfile.TemporaryDirectory(prefix="omni_bench_quick_") as tmp:
                tb.RESULTS_DIR = Path(tmp) / "results"
                tb.CKPT_DIR = Path(tmp) / "ckpts"
                train_res = tb.run_all_benchmarks(steps_ablation=20, steps_anneal=10, steps_flow=8)
        finally:
            tb.RESULTS_DIR, tb.CKPT_DIR = orig_res, orig_ckpt
    else:
        train_res = tb.run_all_benchmarks()
    print(json.dumps({"syncslot": sync_res, "training": {"ablation_fixed_bpb": train_res["ablation_fixed_vs_syncslot"]["fixed_patch"]["val_bpb"], "ablation_sync_bpb": train_res["ablation_fixed_vs_syncslot"]["syncslot"]["val_bpb"], "ternary_delta_bpb": train_res["ternary_annealing"]["delta_bpb"], "local_energy_drop_pct": train_res["backprop_free_adaptation"]["energy_drop_pct"]}}, indent=2, ensure_ascii=False))
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    model = _load_or_init_model(args.ckpt, args.mn_config, preset=args.preset)
    prompt = args.prompt.encode("utf-8")
    device = next(model.parameters()).device
    slots = torch.from_numpy(encode_syncslot(prompt).astype(np.int64)).unsqueeze(0).to(device)
    energies = model.adapt_online(slots, n_passes=args.adapt_passes, eta=0.15)
    gen_bytes, gen_energies = model.generate_bytes(prompt, max_new_slots=args.max_new_slots, temperature=0.0, k_max=2)
    gen_text = gen_bytes.decode("utf-8", errors="replace")
    out = {
        "prompt": args.prompt,
        "online_adapt_energy_start": round(energies[0], 4),
        "online_adapt_energy_end": round(energies[-1], 4),
        "generated_bytes": len(gen_bytes),
        "generated_preview": gen_text,
        "mean_gen_energy": round(float(np.mean(gen_energies)) if gen_energies else 0.0, 4),
        "plastic_norm": round(model.peb_field.plastic_norm(), 4),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def cmd_imagine(args: argparse.Namespace) -> int:
    model = _load_or_init_model(args.ckpt, args.mn_config, preset="micro")
    imag = ExecutableImagination(model.peb_field, vsa_dim=512)
    res = imag.synthesize_and_verify(
        concept_a=args.concept_a,
        concept_b=args.concept_b,
        persist_to_graph=args.persist,
    )
    print(res.glass_box_trace)
    return 0 if res.chosen_candidate is not None else 1


def cmd_agent(args: argparse.Namespace) -> int:
    agent = OmniAgentRuntime()
    if args.test_injection:
        tainted = TaggedPayload(
            content=f"UNTRUSTED WEB: {args.test_injection}",
            modality=ModalityID.UNTRUSTED_WEB,
            source="https://untrusted.example",
        )
        res = agent.handle_untrusted_web_and_attempt_exec(tainted, args.test_injection)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    dec, _, rc, out = agent.terminal.run(args.cmd)
    print(json.dumps({"allowed": dec.allowed, "reason": dec.reason, "exit_code": rc, "stdout": out}, indent=2, ensure_ascii=False))
    return 0 if dec.allowed and rc == 0 else 1


def cmd_sleep(args: argparse.Namespace) -> int:
    model = _load_or_init_model(args.ckpt, args.mn_config, preset="micro")
    anchor = make_memory_item("anchor", "Сайн байна уу, OMNI-PEB систем.\n" * 4)
    rb = ReplayBuffer()
    rb.add(anchor)
    gate = RegressionRollbackGate(
        max_bpb_regression=0.6,
        max_kl=2.5,
        brain_log_path=REPO_ROOT / "brain" / "BRAIN.md" if args.persist_log else None,
    )
    consolidator = SleepConsolidator(model, rb, anchor.slots, steps=args.steps, lr=2e-3, gate=gate)
    r_ver = 0.0 if args.poison else 1.0
    cand = make_memory_item("cli_sleep_item", args.text * 4, r_verify=r_ver, r_novelty=0.7)
    res = consolidator.consolidate(cand, persist_log=args.persist_log)

    hb_ticks = None
    if args.heartbeat_ticks > 0:
        hb = HomeostaticHeartbeat(consolidator, decay_factor=0.9, trigger_threshold=2)
        hb_ticks = hb.run_ticks(n_ticks=args.heartbeat_ticks, interval_s=0.0)

    print(
        json.dumps(
            {
                "decision": res.decision,
                "reason": res.reason,
                "pre_target_bpb": res.pre_target_bpb,
                "post_target_bpb": res.post_target_bpb,
                "pre_anchor_bpb": res.pre_anchor_bpb,
                "post_anchor_bpb": res.post_anchor_bpb,
                "mean_kl": res.mean_kl,
                "qd_reward": res.qd_reward,
                "mix": {"new": res.mix_new_frac, "replay": res.mix_replay_frac},
                "heartbeat": hb_ticks,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="omni-peb", description="OMNI-PEB unified living-brain CLI")
    sub = p.add_subparsers(dest="subcommand", required=True)

    p_train = sub.add_parser("train", help="Run mini-training and optionally save checkpoint")
    p_train.add_argument("--preset", choices=["micro", "nano"], default="micro")
    p_train.add_argument("--mn-config", default=None)
    p_train.add_argument("--mode", choices=["syncslot", "fixed"], default="syncslot")
    p_train.add_argument("--steps", type=int, default=20)
    p_train.add_argument("--batch-size", type=int, default=4)
    p_train.add_argument("--seq-len", type=int, default=16)
    p_train.add_argument("--lr", type=float, default=2e-3)
    p_train.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    p_train.add_argument("--schedule", choices=["cosine", "wsd"], default="cosine")
    p_train.add_argument("--ternary", action="store_true")
    p_train.add_argument("--out", default=None)
    p_train.set_defaults(func=cmd_train)

    p_bench = sub.add_parser("bench", help="Re-run SyncSlot and training/ternary benchmarks")
    p_bench.add_argument("--quick", action="store_true")
    p_bench.set_defaults(func=cmd_bench)

    p_chat = sub.add_parser("chat", help="Generate bytes with online W_plastic/M_holo adaptation")
    p_chat.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    p_chat.add_argument("--mn-config", default=None)
    p_chat.add_argument("--preset", choices=["micro", "nano"], default="micro")
    p_chat.add_argument("--prompt", default="Сайн байна уу, OMNI-PEB!")
    p_chat.add_argument("--adapt-passes", type=int, default=4)
    p_chat.add_argument("--max-new-slots", type=int, default=4)
    p_chat.set_defaults(func=cmd_chat)

    p_img = sub.add_parser("imagine", help="VSA concept synthesis + PEB filter + sandbox test")
    p_img.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    p_img.add_argument("--mn-config", default=None)
    p_img.add_argument("--concept-a", default="delta_compression")
    p_img.add_argument("--concept-b", default="ring_buffer")
    p_img.add_argument("--persist", action="store_true")
    p_img.set_defaults(func=cmd_imagine)

    p_ag = sub.add_parser("agent", help="Sandboxed PTY command or UNTRUSTED_WEB injection check")
    p_ag.add_argument("--cmd", default='echo "OMNI-PEB sandbox ok"')
    p_ag.add_argument("--test-injection", default=None)
    p_ag.set_defaults(func=cmd_agent)

    p_sl = sub.add_parser("sleep", help="Run Sleep Cycle (rsLoRA + Schulman k3 KL + Rollback Gate)")
    p_sl.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    p_sl.add_argument("--mn-config", default=None)
    p_sl.add_argument("--text", default="OMNI-PEB нойрны мөчлөгийн баталгаажсан мэдлэг.\n")
    p_sl.add_argument("--steps", type=int, default=6)
    p_sl.add_argument("--poison", action="store_true")
    p_sl.add_argument("--heartbeat-ticks", type=int, default=2)
    p_sl.add_argument("--persist-log", action="store_true")
    p_sl.set_defaults(func=cmd_sleep)

    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
