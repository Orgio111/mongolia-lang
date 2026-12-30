"""M5 Tests: VSA FFT circular convolution, PEB energy consistency filter, QD reward, and end-to-end synthesis."""

from __future__ import annotations

import importlib.util as _mn_ilu
import unittest as _mn_unittest
if any(_mn_ilu.find_spec(m) is None for m in ('torch',)):
    raise _mn_unittest.SkipTest('requires optional torch')

import torch

from omni_peb.config import OmniPebConfig
from omni_peb.peb_brain import PredictiveCodingField
from omni_peb.vsa_imagination import (
    EnergyConsistencyFilter,
    ExecutableImagination,
    VSASynthesizer,
    quality_diversity_reward,
)


def test_vsa_fft_bind_commutativity_and_unbind():
    vsa = VSASynthesizer(dim=512)
    a = vsa.make_concept_vector(101)
    b = vsa.make_concept_vector(202)
    ab = vsa.bind(a, b)
    ba = vsa.bind(b, a)
    assert torch.allclose(ab, ba, atol=1e-6), "FFT circular convolution must be commutative"

    b_rec = vsa.unbind(ab, a)
    sim = vsa.cosine(b_rec, b)
    assert sim > 0.55, f"Expected strong HRR unbinding recovery, got cosine={sim}"


def test_energy_consistency_filter_accepts_coherent_rejects_noise():
    torch.manual_seed(0)
    peb = PredictiveCodingField(d_model=64, n_levels=3, settle_steps=4, step_size=0.25)
    ef = EnergyConsistencyFilter(peb, vsa_dim=512, max_final_energy=0.65, min_drop_ratio=0.05)
    vsa = VSASynthesizer(dim=512)

    coherent = vsa.bind(vsa.make_concept_vector(1), vsa.make_concept_vector(2))
    contradiction = torch.randn(512) * 5.0  # high-energy inconsistent spike

    r_ok = ef.evaluate(coherent)
    r_bad = ef.evaluate(contradiction)
    assert r_ok["accepted"] is True, f"Coherent vector should pass PEB filter: {r_ok}"
    assert r_bad["accepted"] is False, f"Noisy contradiction must be rejected: {r_bad}"
    assert r_bad["energy_final"] > r_ok["energy_final"]


def test_quality_diversity_reward_zero_on_failure():
    assert quality_diversity_reward(0.0, 1.0, lambda_novel=10.0) == 0.0
    assert quality_diversity_reward(1.0, 0.8, lambda_novel=0.5) > quality_diversity_reward(
        1.0, 0.1, lambda_novel=0.5
    )


def test_end_to_end_concept_synthesis_and_sandbox_verification():
    torch.manual_seed(3)
    cfg = OmniPebConfig.micro()
    peb = PredictiveCodingField(d_model=cfg.d_model, n_levels=3, settle_steps=4)
    imag = ExecutableImagination(peb, vsa_dim=512)

    res = imag.synthesize_and_verify("delta_compression", "ring_buffer", persist_to_graph=False)
    assert res.synthesized_name == "DeltaRingStream"
    assert 0.0 < res.vsa_novelty <= 1.0
    assert len(res.mcts_branches) == 4
    # Draft with ring overflow bug must be rejected, repaired version must pass
    assert any(not c.passed for c in res.all_candidates)
    assert res.chosen_candidate is not None
    assert res.chosen_candidate.passed is True
    assert res.chosen_candidate.r_verify == 1.0
    assert "SYNTH_PASS" in res.chosen_candidate.stdout
    assert "Glass-Box" in res.glass_box_trace
    assert "DeltaRingStream" in res.glass_box_trace
