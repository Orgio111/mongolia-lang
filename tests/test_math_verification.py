"""M2 Mathematical Verification Suite.

Mandatory checks:
1. Central finite-difference gradient check (f64, eps=1e-6, max_err < 1e-7) for
   RMSNorm, SwiGLU, GroupedQueryAttention, RoPE3D, stable_cross_entropy, rsLoRALinear.
2. Stress test on [1000.0, 1001.0, 999.0] and [-1000.0, -1001.0, -999.0] for softmax & CE.
3. Causal Attention backward invariants: sum_j dS_ij == 0 and masked future dS == 0.
4. MoE uniform distribution: L_aux == alpha_aux.
5. KV cache & RTX 4050 <= 5 GB VRAM audit.
6. Additional checks: GatedDeltaNet streaming parity, BitLinear158 STE, Schulman k3 KL >= 0,
   DPO, GRPO, AdamW WD grouping, Muon Newton-Schulz orthogonality, Cosine & WSD schedules.
"""

from __future__ import annotations

import importlib.util as _mn_ilu
import unittest as _mn_unittest
if any(_mn_ilu.find_spec(m) is None for m in ('torch', 'pytest')):
    raise _mn_unittest.SkipTest('requires optional torch/pytest')

import math

import pytest
import torch
import torch.nn as nn

from omni_peb.backbone import FineGrainedSparseMoE, GatedDeltaNet, GroupedQueryAttention
from omni_peb.bitnet import BitLinear158, set_ternary_alpha
from omni_peb.optim_math import (
    CosineWarmupScheduler,
    Muon,
    RMSNorm,
    RoPE3D,
    SwiGLU,
    WSDScheduler,
    audit_kv_cache_and_memory,
    build_adamw_param_groups,
    dpo_loss,
    forward_kl_distill,
    grpo_loss,
    newton_schulz_orthogonalize,
    rsLoRALinear,
    schulman_k3_kl,
    stable_cross_entropy,
    stable_softmax,
)


def _central_fd_max_err(fn, param: torch.Tensor, eps: float = 1e-6) -> float:
    """Computes max absolute error between autograd gradient and f64 central finite differences."""
    assert param.dtype == torch.float64
    if param.grad is not None:
        param.grad.zero_()
    loss = fn(param)
    loss.backward()
    analytic = param.grad.detach().clone()

    fd = torch.zeros_like(param)
    flat_p = param.detach().view(-1)
    flat_fd = fd.view(-1)
    with torch.no_grad():
        for i in range(flat_p.numel()):
            orig = flat_p[i].item()
            flat_p[i] = orig + eps
            lp = fn(param).item()
            flat_p[i] = orig - eps
            lm = fn(param).item()
            flat_p[i] = orig
            flat_fd[i] = (lp - lm) / (2.0 * eps)

    return float((analytic - fd).abs().max().item())


def test_fd_rmsnorm_f64():
    torch.manual_seed(0)
    norm = RMSNorm(6, eps=1e-6).double()
    x = torch.randn(2, 6, dtype=torch.float64, requires_grad=True)
    w_probe = torch.randn(2, 6, dtype=torch.float64)

    err_x = _central_fd_max_err(lambda t: (norm(t) * w_probe).sum(), x)
    err_w = _central_fd_max_err(lambda _: (norm(x.detach()) * w_probe).sum(), norm.weight)
    assert err_x < 1e-7, f"RMSNorm dx max_err={err_x}"
    assert err_w < 1e-7, f"RMSNorm dw max_err={err_w}"


def test_fd_swiglu_f64():
    torch.manual_seed(1)
    layer = SwiGLU(4, 6, 4).double()
    x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    w_probe = torch.randn(2, 4, dtype=torch.float64)

    err_x = _central_fd_max_err(lambda t: (layer(t) * w_probe).sum(), x)
    err_g = _central_fd_max_err(lambda _: (layer(x.detach()) * w_probe).sum(), layer.w_gate.weight)
    assert err_x < 1e-7, f"SwiGLU dx max_err={err_x}"
    assert err_g < 1e-7, f"SwiGLU dW_gate max_err={err_g}"


def test_fd_rope3d_f64():
    torch.manual_seed(2)
    rope = RoPE3D(head_dim=6).double()
    x = torch.randn(1, 2, 3, 6, dtype=torch.float64, requires_grad=True)
    pos_t = torch.tensor([0, 1, 2])
    pos_y = torch.tensor([0, 2, 1])
    pos_x = torch.tensor([1, 0, 3])
    w_probe = torch.randn_like(x)

    err_x = _central_fd_max_err(
        lambda t: (rope.apply(t, pos_t, pos_y, pos_x) * w_probe).sum(), x
    )
    assert err_x < 1e-7, f"RoPE3D dx max_err={err_x}"


def test_fd_attention_f64():
    torch.manual_seed(3)
    attn = GroupedQueryAttention(d_model=8, n_heads=2, n_kv_heads=1).double()
    x = torch.randn(1, 3, 8, dtype=torch.float64, requires_grad=True)
    w_probe = torch.randn_like(x)

    err_x = _central_fd_max_err(lambda t: (attn(t)[0] * w_probe).sum(), x)
    err_q = _central_fd_max_err(
        lambda _: (attn(x.detach())[0] * w_probe).sum(), attn.q_proj.weight
    )
    assert err_x < 1e-7, f"GQA dx max_err={err_x}"
    assert err_q < 1e-7, f"GQA dWq max_err={err_q}"


def test_fd_cross_entropy_f64():
    torch.manual_seed(4)
    logits = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([1, 4, 0])
    err = _central_fd_max_err(lambda t: stable_cross_entropy(t, targets), logits)
    assert err < 1e-7, f"CrossEntropy max_err={err}"


def test_fd_rslora_f64():
    torch.manual_seed(5)
    base = nn.Linear(5, 4, bias=False).double()
    lora = rsLoRALinear(base, rank=2, alpha=4.0).double()
    with torch.no_grad():
        lora.lora_b.copy_(torch.randn_like(lora.lora_b) * 0.2)
    x = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)
    w_probe = torch.randn(2, 4, dtype=torch.float64)

    err_a = _central_fd_max_err(lambda _: (lora(x.detach()) * w_probe).sum(), lora.lora_a)
    err_b = _central_fd_max_err(lambda _: (lora(x.detach()) * w_probe).sum(), lora.lora_b)
    err_x = _central_fd_max_err(lambda t: (lora(t) * w_probe).sum(), x)
    assert err_a < 1e-7 and err_b < 1e-7 and err_x < 1e-7
    assert math.isclose(lora.scaling, 4.0 / math.sqrt(2.0), rel_tol=1e-12)


def test_large_logit_stability_stress():
    for raw in ([1000.0, 1001.0, 999.0], [-1000.0, -1001.0, -999.0]):
        logits = torch.tensor([raw], dtype=torch.float64, requires_grad=True)
        probs = stable_softmax(logits, dim=-1)
        assert torch.isfinite(probs).all()
        assert torch.allclose(probs.sum(dim=-1), torch.ones(1, dtype=torch.float64), atol=1e-12)

        loss = stable_cross_entropy(logits, torch.tensor([1]))
        assert torch.isfinite(loss)
        loss.backward()
        assert torch.isfinite(logits.grad).all()
        assert logits.grad.abs().sum().item() > 0.0


def test_causal_attention_backward_invariants():
    torch.manual_seed(7)
    attn = GroupedQueryAttention(d_model=12, n_heads=2, n_kv_heads=1).double()
    x = torch.randn(1, 5, 12, dtype=torch.float64, requires_grad=True)
    out, _, scores = attn(x, causal=True, return_attn_scores=True)
    scores.retain_grad()
    loss = (out * torch.randn_like(out)).sum()
    loss.backward()

    ds = scores.grad  # [1, H, S, S]
    row_sums = ds.sum(dim=-1).abs().max().item()
    assert row_sums < 1e-10, f"Softmax Jacobian row sum must be 0, got {row_sums}"

    upper_mask = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)
    future_grad = ds[:, :, upper_mask].abs().max().item()
    assert future_grad == 0.0, f"Causal future gradient leak: {future_grad}"


def test_moe_balanced_aux_loss_equals_alpha():
    alpha_aux = 0.025
    n_experts = 8
    dispatch_frac = torch.full((n_experts,), 1.0 / n_experts, dtype=torch.float64)
    mean_prob = torch.full((n_experts,), 1.0 / n_experts, dtype=torch.float64)
    l_aux = FineGrainedSparseMoE.compute_switch_aux_loss(dispatch_frac, mean_prob, alpha_aux)
    assert abs(l_aux.item() - alpha_aux) < 1e-12

    moe = FineGrainedSparseMoE(d_model=16, n_experts=4, top_k=2, expert_dim=16, alpha_aux=0.01)
    y, stats = moe(torch.randn(2, 6, 16))
    assert y.shape == (2, 6, 16)
    assert torch.isfinite(stats["aux_loss"]) and torch.isfinite(stats["z_loss"])


def test_kv_cache_and_rtx4050_memory_audit():
    audit = audit_kv_cache_and_memory(
        d_model=512,
        n_layers=4,
        n_heads=8,
        n_kv_heads=2,
        total_params=20_000_000,
        seq_len=1024,
        batch_size=1,
    )
    assert audit["kv_hybrid_3to1_kb"] < audit["kv_gqa_all_kb"] < audit["kv_mha_all_kb"]
    assert audit["fits_5gb_vram"] == 1.0
    assert audit["weights_158bit_mb"] < audit["weights_bf16_mb"] / 8.0


def test_deltanet_streaming_matches_sequence():
    torch.manual_seed(11)
    dn = GatedDeltaNet(d_model=16, n_heads=4, d_head=4)
    x = torch.randn(2, 6, 16)
    y_full, s_full = dn(x)

    state = None
    ys = []
    for t in range(6):
        yt, state = dn(x[:, t : t + 1, :], state=state)
        ys.append(yt)
    y_stream = torch.cat(ys, dim=1)
    assert torch.allclose(y_full, y_stream, atol=1e-5)
    assert torch.allclose(s_full, state, atol=1e-5)


def test_bitlinear_ste_and_annealing():
    torch.manual_seed(13)
    lin = BitLinear158(16, 12, ternary_alpha=0.0)
    x = torch.randn(4, 16)
    set_ternary_alpha(lin, 1.0)
    trits, _ = lin.quantized_weight()
    assert set(trits.unique().tolist()).issubset({-1.0, 0.0, 1.0})
    y = lin(x)
    y.pow(2).mean().backward()
    assert lin.weight.grad is not None and lin.weight.grad.abs().sum().item() > 0
    packed, gamma = lin.pack_2bit()
    assert packed.shape == (12, 4) and gamma > 0


def test_rl_losses_and_optimizers_and_schedules():
    logp_pol = torch.tensor([-1.2, -0.5, -2.0])
    logp_ref = torch.tensor([-1.0, -0.5, -2.5])
    kl = schulman_k3_kl(logp_pol, logp_ref)
    assert (kl >= 0.0).all()
    assert math.isclose(kl[1].item(), 0.0, abs_tol=1e-12)

    s_logits = torch.randn(2, 8)
    t_logits = torch.randn(2, 8)
    assert torch.isfinite(forward_kl_distill(s_logits, t_logits, temperature=2.0))

    dpo = dpo_loss(
        torch.tensor([-1.0]), torch.tensor([-2.0]), torch.tensor([-1.2]), torch.tensor([-1.8])
    )
    assert torch.isfinite(dpo) and dpo.item() > 0.0

    lp_new = torch.randn(4, 6, requires_grad=True)
    lp_old = lp_new.detach().clone()
    lp_ref = lp_new.detach().clone() - 0.1
    rewards = torch.tensor([1.5, 0.0, 0.8, 0.0])
    g_loss, g_stats = grpo_loss(lp_new, lp_old, lp_ref, rewards)
    assert torch.isfinite(g_loss) and g_stats["kl"] >= 0.0
    g_loss.backward()
    assert lp_new.grad is not None

    # AdamW WD grouping check
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(10, 8)
            self.norm = RMSNorm(8)
            self.fc = nn.Linear(8, 8, bias=True)

        def forward(self, idx):
            return self.fc(self.norm(self.embed(idx)))

    tiny = Tiny()
    groups = build_adamw_param_groups(tiny, lr=1e-3, weight_decay=0.1)
    by_name = {g["name"]: g for g in groups}
    assert by_name["decay"]["weight_decay"] == 0.1
    assert by_name["no_decay"]["weight_decay"] == 0.0
    no_decay_ids = {id(p) for p in by_name["no_decay"]["params"]}
    assert id(tiny.embed.weight) in no_decay_ids
    assert id(tiny.norm.weight) in no_decay_ids
    assert id(tiny.fc.bias) in no_decay_ids

    # Muon Newton-Schulz produces nearly orthogonal matrix
    g = torch.randn(16, 16)
    orth = newton_schulz_orthogonalize(g, steps=5)
    eye_approx = orth @ orth.t()
    diag_std = eye_approx.diag().std().item()
    assert diag_std < 0.25, f"Muon NS diagonal spread too large: {diag_std}"

    opt = Muon(tiny.parameters(), lr=0.01)
    tiny(torch.tensor([1, 2])).sum().backward()
    opt.step()

    # Cosine & WSD schedules
    cos = CosineWarmupScheduler(opt, warmup_steps=5, total_steps=20, min_lr_ratio=0.1)
    assert cos.lr_multiplier(0) < cos.lr_multiplier(4) == 1.0
    assert math.isclose(cos.lr_multiplier(20), 0.1, abs_tol=1e-6)
    wsd = WSDScheduler(opt, warmup_steps=4, stable_steps=6, decay_steps=10, min_lr_ratio=0.05)
    assert wsd.lr_multiplier(5) == 1.0
    assert math.isclose(wsd.lr_multiplier(20), 0.05, abs_tol=1e-6)

    # Verify Muon adamw_lr is scaled identically to lr by both schedulers
    opt_m = Muon(tiny.parameters(), lr=0.02, adamw_lr=4e-4)
    cos_m = CosineWarmupScheduler(opt_m, warmup_steps=4, total_steps=10, min_lr_ratio=0.1)
    cos_m.step()  # step 0 -> mult = 0.25
    assert math.isclose(opt_m.param_groups[0]["lr"], 0.005, rel_tol=1e-6)
    assert math.isclose(opt_m.param_groups[0]["adamw_lr"], 1e-4, rel_tol=1e-6)

    opt_w = Muon(tiny.parameters(), lr=0.02, adamw_lr=4e-4)
    wsd_m = WSDScheduler(opt_w, warmup_steps=2, stable_steps=2, decay_steps=4, min_lr_ratio=0.1)
    wsd_m.step()  # step 0 -> mult = 0.5
    assert math.isclose(opt_w.param_groups[0]["adamw_lr"], 2e-4, rel_tol=1e-6)

    # Verify LoopedReasoningCore early-halt keeps weights normalized to 1.0
    from omni_peb.backbone import Hybrid3to1Stack
    from omni_peb.peb_brain import LoopedReasoningCore

    stack = Hybrid3to1Stack(d_model=16, n_layers=2, n_heads=2, n_kv_heads=1, n_experts=2, top_k=1, expert_dim=16)
    core = LoopedReasoningCore(stack, d_model=16, default_k_max=4)
    with torch.no_grad():
        core.halt_gate.weight.zero_()
        core.halt_gate.bias.fill_(10.0)  # p_halt ~ 0.99995 -> triggers immediate early halt
    out_h, stats_h = core(torch.randn(1, 3, 16))
    assert torch.isfinite(out_h).all()
    assert math.isclose(float(stats_h["mean_loops"].item()), 1.0, abs_tol=1e-4)
