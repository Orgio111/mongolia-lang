"""Verified mathematical primitives, optimizers (AdamW/Muon), LR schedules, RL losses, and memory audits."""

from __future__ import annotations

import copy
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Preserves float32 and float64 dtypes natively so f64 finite-difference checks
    stay accurate to < 1e-7; only upcasts fp16/bf16 intermediates to float32.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        work = x.float() if orig_dtype in (torch.float16, torch.bfloat16) else x
        rms = torch.rsqrt(work.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = work * rms * self.weight.to(work.dtype)
        return out.to(orig_dtype)


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward projection: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: Optional[int] = None,
        bias: bool = False,
        linear_cls=nn.Linear,
    ):
        super().__init__()
        out_dim = out_features if out_features is not None else in_features
        self.w_gate = linear_cls(in_features, hidden_features, bias=bias)
        self.w_up = linear_cls(in_features, hidden_features, bias=bias)
        self.w_down = linear_cls(hidden_features, out_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class RoPE3D(nn.Module):
    """3D Rotary Position Embedding splitting head_dim across (time, y, x)."""

    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE3D, got {head_dim}")
        self.head_dim = head_dim
        self.base = base
        n_pairs = head_dim // 2
        p_t = n_pairs // 3 + (1 if n_pairs % 3 > 0 else 0)
        p_y = n_pairs // 3 + (1 if n_pairs % 3 > 1 else 0)
        p_x = n_pairs - p_t - p_y
        self.pair_counts = (p_t, p_y, p_x)

        for name, p in (("inv_freq_t", p_t), ("inv_freq_y", p_y), ("inv_freq_x", p_x)):
            if p > 0:
                idx = torch.arange(0, p, dtype=torch.float64)
                inv = 1.0 / (base ** (idx / max(p, 1)))
            else:
                inv = torch.zeros(0, dtype=torch.float64)
            self.register_buffer(name, inv, persistent=False)

    def _compute_angles(
        self,
        pos_t: torch.Tensor,
        pos_y: torch.Tensor,
        pos_x: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        parts: List[torch.Tensor] = []
        for pos, buf_name in (
            (pos_t, "inv_freq_t"),
            (pos_y, "inv_freq_y"),
            (pos_x, "inv_freq_x"),
        ):
            inv_freq = getattr(self, buf_name)
            if inv_freq.numel() == 0:
                continue
            p = pos.to(device=inv_freq.device, dtype=work_dtype)
            ang = p.unsqueeze(-1) * inv_freq.to(work_dtype)
            parts.append(ang)
        return torch.cat(parts, dim=-1)  # [..., head_dim // 2]

    def apply(
        self,
        x: torch.Tensor,
        pos_t: torch.Tensor,
        pos_y: Optional[torch.Tensor] = None,
        pos_x: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Applies 3D RoPE to `x` of shape `[B, H, S, D]`."""
        orig_dtype = x.dtype
        work = x.float() if orig_dtype in (torch.float16, torch.bfloat16) else x
        if pos_y is None:
            pos_y = torch.zeros_like(pos_t)
        if pos_x is None:
            pos_x = torch.zeros_like(pos_t)

        angles = self._compute_angles(pos_t, pos_y, pos_x, work.dtype).to(work.device)
        if angles.ndim == 2:
            # [S, D/2] -> [1, 1, S, D/2]
            angles = angles.unsqueeze(0).unsqueeze(0)
        elif angles.ndim == 3:
            # [B, S, D/2] -> [B, 1, S, D/2]
            angles = angles.unsqueeze(1)

        cos = torch.cos(angles)
        sin = torch.sin(angles)
        x1 = work[..., 0::2]
        x2 = work[..., 1::2]
        rot1 = x1 * cos - x2 * sin
        rot2 = x1 * sin + x2 * cos
        out = torch.stack((rot1, rot2), dim=-1).flatten(-2)
        return out.to(orig_dtype)


def stable_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Log-Sum-Exp stabilized softmax immune to large-logit overflow."""
    shifted = logits - logits.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(shifted)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


def stable_log_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Log-Sum-Exp stabilized log-softmax immune to overflow/underflow."""
    shifted = logits - logits.max(dim=dim, keepdim=True).values
    lse = torch.log(torch.exp(shifted).sum(dim=dim, keepdim=True))
    return shifted - lse


def stable_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> torch.Tensor:
    """Numerically stable Cross-Entropy built directly on explicit Log-Sum-Exp."""
    orig_dtype = logits.dtype
    work = logits.float() if orig_dtype in (torch.float16, torch.bfloat16) else logits
    flat_logits = work.reshape(-1, work.shape[-1])
    flat_targets = targets.reshape(-1)
    valid_mask = flat_targets != ignore_index
    safe_targets = flat_targets.masked_fill(~valid_mask, 0)

    log_probs = stable_log_softmax(flat_logits, dim=-1)
    nll = -log_probs.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    nll = nll * valid_mask.to(nll.dtype)

    if reduction == "none":
        return nll.reshape(targets.shape)
    if reduction == "sum":
        return nll.sum()
    denom = valid_mask.sum().clamp_min(1).to(nll.dtype)
    return nll.sum() / denom


class rsLoRALinear(nn.Module):
    """Rank-Stabilized LoRA wrapper using exact `alpha / sqrt(rank)` scaling."""

    def __init__(
        self,
        base: nn.Module,
        rank: int = 8,
        alpha: float = 16.0,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / math.sqrt(rank)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.merged = False
        self._snapshot: Optional[Dict[str, torch.Tensor]] = None

        for p in self.base.parameters():
            p.requires_grad_(False)

        ref_w = self.base.weight
        self.lora_a = nn.Parameter(
            torch.empty(rank, self.in_features, dtype=ref_w.dtype, device=ref_w.device)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(self.out_features, rank, dtype=ref_w.dtype, device=ref_w.device)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_b @ self.lora_a) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.merged:
            delta = (x @ self.lora_a.t()) @ self.lora_b.t()
            out = out + delta * self.scaling
        return out

    @torch.no_grad()
    def merge(self) -> None:
        if not self.merged:
            self.base.weight.add_(self.delta_weight().to(self.base.weight.dtype))
            self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if self.merged:
            self.base.weight.sub_(self.delta_weight().to(self.base.weight.dtype))
            self.merged = False

    @torch.no_grad()
    def snapshot(self) -> None:
        self._snapshot = {
            "lora_a": self.lora_a.detach().clone(),
            "lora_b": self.lora_b.detach().clone(),
            "base_w": self.base.weight.detach().clone(),
            "merged": torch.tensor(int(self.merged)),
        }

    @torch.no_grad()
    def restore(self) -> None:
        if self._snapshot is None:
            raise RuntimeError("No rsLoRA snapshot available to restore")
        self.lora_a.copy_(self._snapshot["lora_a"])
        self.lora_b.copy_(self._snapshot["lora_b"])
        self.base.weight.copy_(self._snapshot["base_w"])
        self.merged = bool(int(self._snapshot["merged"].item()))


def schulman_k3_kl(
    logp_policy: torch.Tensor,
    logp_ref: torch.Tensor,
    clamp_val: float = 20.0,
) -> torch.Tensor:
    """Non-negative unbiased Schulman k3 reverse-KL estimator: r - ln(r) - 1 >= 0."""
    log_r = (logp_ref - logp_policy).clamp(-clamp_val, clamp_val)
    r = torch.exp(log_r)
    return (r - log_r - 1.0).clamp_min(0.0)


def forward_kl_distill(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Temperature-scaled Forward KL distillation loss KL(p_teacher || p_student)."""
    t = max(temperature, 1e-6)
    p_t = stable_softmax(teacher_logits / t, dim=-1)
    log_p_t = stable_log_softmax(teacher_logits / t, dim=-1)
    log_p_s = stable_log_softmax(student_logits / t, dim=-1)
    kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()
    return kl * (t * t)


def dpo_loss(
    pi_chosen_logp: torch.Tensor,
    pi_rejected_logp: torch.Tensor,
    ref_chosen_logp: torch.Tensor,
    ref_rejected_logp: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """Direct Preference Optimization loss."""
    logits = beta * (
        (pi_chosen_logp - ref_chosen_logp) - (pi_rejected_logp - ref_rejected_logp)
    )
    return -F.logsigmoid(logits).mean()


def grpo_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    logp_ref: torch.Tensor,
    rewards: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    kl_beta: float = 0.04,
    dr_grpo: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Critic-free GRPO with DAPO asymmetric clipping, Dr. GRPO scaling, and Schulman k3 KL."""
    if rewards.ndim != 1:
        raise ValueError("rewards must be 1D [G]")
    if mask is None:
        mask = torch.ones_like(logp_new)
    mask_f = mask.to(logp_new.dtype)

    centered = rewards - rewards.mean()
    if dr_grpo:
        # Dr. GRPO removes length & std normalization bias while keeping sign/scale stable.
        advantages = centered
    else:
        advantages = centered / (rewards.std(unbiased=False) + 1e-6)
    adv = advantages.unsqueeze(-1).expand_as(logp_new)

    ratio = torch.exp((logp_new - logp_old).clamp(-10.0, 10.0))
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    surr = torch.minimum(ratio * adv, clipped * adv)
    kl = schulman_k3_kl(logp_new, logp_ref)
    token_loss = -(surr - kl_beta * kl) * mask_f

    denom = float(mask.shape[-1]) * rewards.shape[0] if dr_grpo else mask_f.sum().clamp_min(1.0)
    loss = token_loss.sum() / denom
    mean_kl = float(((kl * mask_f).sum() / mask_f.sum().clamp_min(1.0)).detach().item())
    return loss, {"kl": mean_kl, "mean_reward": float(rewards.mean().detach().item())}


def build_adamw_param_groups(
    model: nn.Module,
    lr: float = 3e-4,
    weight_decay: float = 0.1,
) -> List[Dict]:
    """Separates parameters into decayed 2D weights and zero-WD bias/norm/embedding groups."""
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    norm_modules = tuple(
        m for m in model.modules() if isinstance(m, (RMSNorm, nn.LayerNorm, nn.BatchNorm1d))
    )
    norm_param_ids = {id(p) for m in norm_modules for p in m.parameters(recurse=False)}
    embed_param_ids = {
        id(p)
        for m in model.modules()
        if isinstance(m, nn.Embedding)
        for p in m.parameters(recurse=False)
    }

    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        lname = name.lower()
        is_no_decay = (
            p.ndim < 2
            or lname.endswith(".bias")
            or lname == "bias"
            or "norm" in lname
            or "embed" in lname
            or "pos_" in lname
            or id(p) in norm_param_ids
            or id(p) in embed_param_ids
        )
        if is_no_decay:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    groups: List[Dict] = []
    if decay_params:
        groups.append({"params": decay_params, "lr": lr, "weight_decay": weight_decay, "name": "decay"})
    if no_decay_params:
        groups.append({"params": no_decay_params, "lr": lr, "weight_decay": 0.0, "name": "no_decay"})
    return groups


def newton_schulz_orthogonalize(
    g: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization with exact Muon coefficients."""
    a, b, c = 3.4445, -4.7750, 2.0315
    assert g.ndim == 2
    work = g.float() if g.dtype in (torch.float16, torch.bfloat16) else g.clone()
    transposed = False
    if work.shape[0] > work.shape[1]:
        work = work.t()
        transposed = True
    work = work / (work.norm() + eps)
    for _ in range(steps):
        gram = work @ work.t()
        poly = b * gram + c * (gram @ gram)
        work = a * work + poly @ work
    if transposed:
        work = work.t()
    return work.to(g.dtype)


class Muon(torch.optim.Optimizer):
    """Hybrid Muon optimizer: Newton-Schulz orthogonalized momentum for 2D hidden matrices,
    decoupled AdamW fallback for 1D/bias/norm/embedding tensors.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        adamw_lr: float = 3e-4,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            adamw_lr=adamw_lr,
            betas=betas,
            eps=eps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            muon_lr = group["lr"]
            adam_lr = group["adamw_lr"]
            mom = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            b1, b2 = group["betas"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if p.ndim == 2 and min(p.shape) >= 2 and not group.get("force_adamw", False):
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    update = g.add(buf, alpha=mom) if nesterov else buf
                    orth = newton_schulz_orthogonalize(update, steps=ns_steps)
                    scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                    if wd > 0.0:
                        p.mul_(1.0 - muon_lr * wd)
                    p.add_(orth, alpha=-muon_lr * scale)
                else:
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1 = 1.0 - b1**t
                    bc2 = 1.0 - b2**t
                    if wd > 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - adam_lr * wd)
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(m, denom, value=-adam_lr / bc1)
        return loss


class CosineWarmupScheduler:
    """Linear warmup followed by cosine decay down to `min_lr_ratio * max_lr`."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float = 0.1,
    ):
        self.optimizer = optimizer
        self.warmup_steps = max(0, warmup_steps)
        self.total_steps = max(1, total_steps)
        self.min_lr_ratio = min_lr_ratio
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self.base_adamw_lrs = [g.get("adamw_lr") for g in optimizer.param_groups]
        self.step_num = 0

    def lr_multiplier(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return float(step + 1) / float(self.warmup_steps)
        if step >= self.total_steps:
            return self.min_lr_ratio
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

    def step(self) -> float:
        mult = self.lr_multiplier(self.step_num)
        for group, base_lr, base_adamw in zip(
            self.optimizer.param_groups, self.base_lrs, self.base_adamw_lrs
        ):
            group["lr"] = base_lr * mult
            if base_adamw is not None:
                group["adamw_lr"] = base_adamw * mult
        self.step_num += 1
        return self.optimizer.param_groups[0]["lr"]


class WSDScheduler:
    """Warmup-Stable-Decay learning rate schedule."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        stable_steps: int,
        decay_steps: int,
        min_lr_ratio: float = 0.05,
    ):
        self.optimizer = optimizer
        self.warmup_steps = max(0, warmup_steps)
        self.stable_steps = max(0, stable_steps)
        self.decay_steps = max(1, decay_steps)
        self.min_lr_ratio = min_lr_ratio
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self.base_adamw_lrs = [g.get("adamw_lr") for g in optimizer.param_groups]
        self.step_num = 0

    def lr_multiplier(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return float(step + 1) / float(self.warmup_steps)
        s_end = self.warmup_steps + self.stable_steps
        if step < s_end:
            return 1.0
        d_prog = min(1.0, (step - s_end) / float(self.decay_steps))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * (1.0 - d_prog)

    def step(self) -> float:
        mult = self.lr_multiplier(self.step_num)
        for group, base_lr, base_adamw in zip(
            self.optimizer.param_groups, self.base_lrs, self.base_adamw_lrs
        ):
            group["lr"] = base_lr * mult
            if base_adamw is not None:
                group["adamw_lr"] = base_adamw * mult
        self.step_num += 1
        return self.optimizer.param_groups[0]["lr"]


def audit_kv_cache_and_memory(
    d_model: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    total_params: int,
    seq_len: int = 1024,
    batch_size: int = 1,
    bytes_per_elem: int = 2,
    vram_budget_mb: float = 5120.0,
) -> Dict[str, float]:
    """Analytical KV-cache (MHA vs GQA vs Hybrid 3:1) and RTX 4050 VRAM budget audit."""
    d_head = d_model // n_heads
    n_attn_layers = max(1, n_layers // 4)
    n_ssm_layers = max(0, n_layers - n_attn_layers)

    kv_mha_all = 2 * n_layers * batch_size * seq_len * n_heads * d_head * bytes_per_elem
    kv_gqa_all = 2 * n_layers * batch_size * seq_len * n_kv_heads * d_head * bytes_per_elem
    kv_hybrid = 2 * n_attn_layers * batch_size * seq_len * n_kv_heads * d_head * bytes_per_elem
    # Gated DeltaNet recurrent state is O(1) in seq_len: [B, H, d_head, d_head]
    ssm_state = n_ssm_layers * batch_size * n_heads * d_head * d_head * bytes_per_elem

    weights_bf16_mb = (total_params * 2) / (1024.0 * 1024.0)
    weights_ternary_mb = (total_params * 1.58 / 8.0) / (1024.0 * 1024.0)
    # Training peak: BF16 weights + BF16 grads + FP32 AdamW (m, v) + activations estimate
    optim_fp32_mb = (total_params * 8) / (1024.0 * 1024.0)
    grads_bf16_mb = weights_bf16_mb
    activations_mb = (batch_size * seq_len * d_model * n_layers * 8 * bytes_per_elem) / (
        1024.0 * 1024.0
    )
    runtime_total_mb = (
        weights_bf16_mb + grads_bf16_mb + optim_fp32_mb + activations_mb + (kv_hybrid + ssm_state) / (1024.0 * 1024.0)
    )
    inference_ternary_mb = weights_ternary_mb + (kv_hybrid + ssm_state) / (1024.0 * 1024.0) + 64.0

    return {
        "total_params": float(total_params),
        "kv_mha_all_kb": round(kv_mha_all / 1024.0, 2),
        "kv_gqa_all_kb": round(kv_gqa_all / 1024.0, 2),
        "kv_hybrid_3to1_kb": round(kv_hybrid / 1024.0, 2),
        "ssm_state_kb": round(ssm_state / 1024.0, 2),
        "kv_reduction_vs_mha_x": round(kv_mha_all / max(1, kv_hybrid + ssm_state), 2),
        "weights_bf16_mb": round(weights_bf16_mb, 2),
        "weights_158bit_mb": round(weights_ternary_mb, 2),
        "train_peak_est_rtx4050_mb": round(runtime_total_mb, 2),
        "infer_ternary_est_mb": round(inference_ternary_mb, 2),
        "fits_5gb_vram": float(runtime_total_mb <= vram_budget_mb),
    }


def clone_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def restore_state_dict(model: nn.Module, snapshot: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        cur = model.state_dict()
        for k, v in snapshot.items():
            cur[k].copy_(v)
    # Keep unused import warning away while offering helper if needed
    _ = copy.deepcopy
