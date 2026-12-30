"""M7 Tests: Sleep Cycle rollback on poison/regression (bit-for-bit restoration),
commit on verified data + 50% replay, and Homeostatic Heartbeat decay demo.
"""

from __future__ import annotations

import importlib.util as _mn_ilu
import unittest as _mn_unittest
if any(_mn_ilu.find_spec(m) is None for m in ('torch',)):
    raise _mn_unittest.SkipTest('requires optional torch')

import torch

from omni_peb.config import OmniPebConfig
from omni_peb.model import OmniPebModel
from omni_peb.optim_math import clone_state_dict
from omni_peb.sleep_learner import (
    HomeostaticHeartbeat,
    RegressionRollbackGate,
    ReplayBuffer,
    SleepConsolidator,
    make_memory_item,
)


def _all_params_equal(model: OmniPebModel, snapshot: dict) -> bool:
    for k, v in model.state_dict().items():
        if not torch.equal(v, snapshot[k]):
            return False
    return True


def test_sleep_cycle_rollback_on_poison_data_bit_exact():
    torch.manual_seed(0)
    model = OmniPebModel(OmniPebConfig.micro())
    anchor = make_memory_item("anchor", "Сайн байна уу! fn main() { return 0; }\n" * 4)
    rb = ReplayBuffer()
    rb.add(anchor)

    pre_snap = clone_state_dict(model)
    consolidator = SleepConsolidator(model, rb, anchor.slots, steps=6, lr=2e-3)

    poison = make_memory_item("poison", "CORRUPTED FALSE DATA !!! rm -rf /", r_verify=0.0, r_novelty=1.0)
    res = consolidator.consolidate(poison)
    assert res.decision == "rollback"
    assert res.qd_reward == 0.0
    assert _all_params_equal(model, pre_snap), "Rollback must preserve every tensor bit-for-bit"


def test_sleep_cycle_rollback_on_kl_or_regression_gate():
    torch.manual_seed(1)
    model = OmniPebModel(OmniPebConfig.micro())
    anchor = make_memory_item("anchor", "Монгол хэл + SyncSlot + PEB тархи.\n" * 4)
    rb = ReplayBuffer()
    rb.add(anchor)

    pre_snap = clone_state_dict(model)
    # Force an ultra-tight KL gate with high LR so rollback triggers post-training
    tight_gate = RegressionRollbackGate(max_bpb_regression=0.001, max_kl=1e-6)
    consolidator = SleepConsolidator(
        model, rb, anchor.slots, steps=6, lr=5e-2, kl_beta=0.0, gate=tight_gate
    )
    cand = make_memory_item("aggressive_update", "zzzz qqqq xxxx !!!! @@@@ ####\n" * 5, r_verify=1.0)
    res = consolidator.consolidate(cand)
    assert res.decision == "rollback", f"Expected gate rollback, got {res}"
    assert res.steps_run == 6
    assert _all_params_equal(model, pre_snap), "Post-training rollback must restore bit-for-bit"


def test_sleep_cycle_commits_verified_knowledge_with_replay():
    torch.manual_seed(2)
    model = OmniPebModel(OmniPebConfig.micro())
    anchor = make_memory_item("anchor", "Сайн байна уу, OMNI-PEB систем.\n" * 4)
    rb = ReplayBuffer()
    rb.add(anchor)

    good_new = make_memory_item(
        "verified_delta_ring",
        "DeltaRingStream нь зөрүү хавтан ба цагираг буферийг нэгтгэнэ.\n" * 4,
        r_verify=1.0,
        r_novelty=0.8,
    )
    gate = RegressionRollbackGate(max_bpb_regression=0.5, max_kl=2.0)
    consolidator = SleepConsolidator(
        model, rb, anchor.slots, steps=12, lr=3e-3, kl_beta=0.2, gate=gate
    )
    res = consolidator.consolidate(good_new)
    assert res.decision == "commit", f"Expected commit, got {res}"
    assert res.mix_new_frac == 0.5 and res.mix_replay_frac == 0.5
    assert res.mean_kl >= 0.0
    assert res.post_target_bpb < res.pre_target_bpb, (
        f"Target BPB should drop: {res.pre_target_bpb} -> {res.post_target_bpb}"
    )
    assert len(rb.items) == 2


def test_homeostatic_heartbeat_decays_and_triggers_sleep():
    torch.manual_seed(3)
    model = OmniPebModel(OmniPebConfig.micro())
    # Seed non-zero plastic weights
    with torch.no_grad():
        model.peb_field.w_plastic_0.fill_(0.1)
    start_norm = model.peb_field.plastic_norm()

    anchor = make_memory_item("anchor", "fn omni() { return 1; }\n" * 4)
    rb = ReplayBuffer()
    rb.add(anchor)
    gate = RegressionRollbackGate(max_bpb_regression=1.0, max_kl=2.0)
    consolidator = SleepConsolidator(model, rb, anchor.slots, steps=4, lr=2e-3, gate=gate)
    hb = HomeostaticHeartbeat(consolidator, decay_factor=0.85, trigger_threshold=1)
    hb.enqueue(make_memory_item("queued_fact", "PEB тэнцвэрт энерги буурна.\n" * 4, r_verify=1.0))

    ticks = hb.run_ticks(n_ticks=3, interval_s=0.0)
    assert len(ticks) == 3
    assert ticks[0]["sleep_cycle"] is not None
    assert ticks[1]["sleep_cycle"] is None
    assert model.peb_field.plastic_norm() < start_norm


def test_sleep_cycle_restores_requires_grad_and_gates_post_merge_ternary():
    torch.manual_seed(4)
    cfg = OmniPebConfig.micro()
    cfg.use_bitnet = True
    model = OmniPebModel(cfg)
    model.set_ternary_alpha(1.0)
    model.eval()
    assert all(p.requires_grad for p in model.parameters())

    anchor = make_memory_item("anchor", "Сайн байна уу, OMNI-PEB систем.\n" * 4)
    rb = ReplayBuffer()
    rb.add(anchor)
    cand = make_memory_item("merged_check", "DeltaRingStream тест өгөгдөл.\n" * 4, r_verify=1.0)
    gate = RegressionRollbackGate(max_bpb_regression=0.5, max_kl=2.0)
    consolidator = SleepConsolidator(model, rb, anchor.slots, steps=4, lr=3e-3, gate=gate)
    res = consolidator.consolidate(cand)
    assert all(p.requires_grad for p in model.parameters())
    assert model.training is False
    if res.decision == "commit":
        from omni_peb.sleep_learner import _eval_bpb

        actual_post = round(_eval_bpb(model, cand.slots, seq_len=16), 4)
        assert abs(res.post_target_bpb - actual_post) < 1e-3
