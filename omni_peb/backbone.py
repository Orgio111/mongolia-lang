"""Hybrid 3:1 Backbone: Gated DeltaNet (Linear SSM), GQA + 3D-RoPE, and Block-Sparse MoE."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni_peb.optim_math import RMSNorm, RoPE3D, SwiGLU, stable_softmax


class GroupedQueryAttention(nn.Module):
    """Grouped Query Attention with 3D-RoPE, causal mask, and incremental KV cache."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        bias: bool = False,
        linear_cls=nn.Linear,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if n_heads % n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.q_proj = linear_cls(d_model, n_heads * self.d_head, bias=bias)
        self.k_proj = linear_cls(d_model, n_kv_heads * self.d_head, bias=bias)
        self.v_proj = linear_cls(d_model, n_kv_heads * self.d_head, bias=bias)
        self.o_proj = linear_cls(n_heads * self.d_head, d_model, bias=bias)
        self.rope = RoPE3D(self.d_head)

    def forward(
        self,
        x: torch.Tensor,
        pos_t: Optional[torch.Tensor] = None,
        pos_y: Optional[torch.Tensor] = None,
        pos_x: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        causal: bool = True,
        return_attn_scores: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Optional[torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        device = x.device

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.d_head).transpose(1, 2)

        past_len = kv_cache[0].shape[2] if kv_cache is not None else 0
        if pos_t is None:
            pos_t = torch.arange(past_len, past_len + seq_len, device=device)

        q = self.rope.apply(q, pos_t, pos_y, pos_x)
        k = self.rope.apply(k, pos_t, pos_y, pos_x)

        if kv_cache is not None:
            k_all = torch.cat([kv_cache[0], k], dim=2)
            v_all = torch.cat([kv_cache[1], v], dim=2)
        else:
            k_all, v_all = k, v
        new_cache = (k_all, v_all)

        if self.n_rep > 1:
            k_exp = k_all.repeat_interleave(self.n_rep, dim=1)
            v_exp = v_all.repeat_interleave(self.n_rep, dim=1)
        else:
            k_exp, v_exp = k_all, v_all

        total_k = k_exp.shape[2]
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scale
        if causal:
            q_idx = torch.arange(past_len, past_len + seq_len, device=device).unsqueeze(1)
            k_idx = torch.arange(total_k, device=device).unsqueeze(0)
            mask = k_idx > q_idx
            mask_val = -1e9 if scores.dtype in (torch.float32, torch.float64) else -1e4
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), mask_val)

        attn_probs = stable_softmax(scores, dim=-1)
        out = torch.matmul(attn_probs, v_exp)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out = self.o_proj(out)

        if return_attn_scores:
            return out, new_cache, scores
        return out, new_cache, None


class GatedDeltaNet(nn.Module):
    """Linear recurrent Delta-Rule SSM with O(1) memory state per head.

    Recurrence:
        S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T
        o_t = S_t q_t
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: Optional[int] = None,
        bias: bool = False,
        linear_cls=nn.Linear,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head if d_head is not None else d_model // n_heads
        inner = n_heads * self.d_head

        self.q_proj = linear_cls(d_model, inner, bias=bias)
        self.k_proj = linear_cls(d_model, inner, bias=bias)
        self.v_proj = linear_cls(d_model, inner, bias=bias)
        self.alpha_proj = linear_cls(d_model, n_heads, bias=True)
        self.beta_proj = linear_cls(d_model, n_heads, bias=True)
        self.g_proj = linear_cls(d_model, inner, bias=bias)
        self.o_norm = RMSNorm(self.d_head)
        self.o_proj = linear_cls(inner, d_model, bias=bias)

        # Initialize forget gate close to retaining memory (alpha ~ 0.88).
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, -1.0)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.d_head)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.d_head)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.d_head)
        g = F.silu(self.g_proj(x)).view(bsz, seq_len, self.n_heads, self.d_head)

        q = F.normalize(q, p=2, dim=-1, eps=1e-6)
        k = F.normalize(k, p=2, dim=-1, eps=1e-6)
        alpha = torch.sigmoid(self.alpha_proj(x)).unsqueeze(-1).unsqueeze(-1)  # [B, S, H, 1, 1]
        beta = torch.sigmoid(self.beta_proj(x)).unsqueeze(-1)  # [B, S, H, 1]

        if state is None:
            s = torch.zeros(
                bsz, self.n_heads, self.d_head, self.d_head, device=x.device, dtype=x.dtype
            )
        else:
            s = state

        outputs: List[torch.Tensor] = []
        for t in range(seq_len):
            kt = k[:, t]  # [B, H, D]
            vt = v[:, t]
            qt = q[:, t]
            at = alpha[:, t]  # [B, H, 1, 1]
            bt = beta[:, t]  # [B, H, 1]
            # S_prev @ k_t -> [B, H, D]
            pred_v = torch.einsum("bhde,bhe->bhd", s, kt)
            delta = bt * (vt - pred_v)
            s = at * s + torch.einsum("bhd,bhe->bhde", delta, kt)
            ot = torch.einsum("bhde,bhe->bhd", s, qt)
            outputs.append(ot)

        out = torch.stack(outputs, dim=1)  # [B, S, H, D]
        out = self.o_norm(out) * g
        out = self.o_proj(out.reshape(bsz, seq_len, self.n_heads * self.d_head))
        return out, s


class FineGrainedSparseMoE(nn.Module):
    """Block-sparse cortical columns (Fine-Grained Top-k Sparse MoE).

    Supports both Switch auxiliary loss `L_aux = alpha_aux * N * sum(f_i * P_i)`
    (equals `alpha_aux` on perfectly balanced uniform routing), router z-loss,
    and optional auxiliary-loss-free dynamic routing bias.
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 4,
        top_k: int = 2,
        expert_dim: int = 128,
        alpha_aux: float = 0.01,
        alpha_z: float = 1e-3,
        use_aux_free_bias: bool = True,
        bias_update_rate: float = 1e-3,
        linear_cls=nn.Linear,
    ):
        super().__init__()
        if top_k < 1 or top_k > n_experts:
            raise ValueError(f"top_k ({top_k}) must be in [1, {n_experts}]")
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.expert_dim = expert_dim
        self.alpha_aux = alpha_aux
        self.alpha_z = alpha_z
        self.use_aux_free_bias = use_aux_free_bias
        self.bias_update_rate = bias_update_rate

        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(n_experts))
        self.experts = nn.ModuleList(
            [SwiGLU(d_model, expert_dim, d_model, bias=False, linear_cls=linear_cls) for _ in range(n_experts)]
        )

    @staticmethod
    def compute_switch_aux_loss(
        dispatch_frac: torch.Tensor,
        mean_router_prob: torch.Tensor,
        alpha_aux: float,
    ) -> torch.Tensor:
        """Switch aux loss: `alpha_aux * N * sum_i(f_i * P_i)`."""
        n = float(dispatch_frac.shape[-1])
        return alpha_aux * n * (dispatch_frac * mean_router_prob).sum()

    def forward(
        self,
        x: torch.Tensor,
        energy_gate: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        orig_shape = x.shape
        flat_x = x.reshape(-1, self.d_model)
        num_tokens = flat_x.shape[0]

        router_logits = self.router(flat_x)
        router_probs = stable_softmax(router_logits, dim=-1)
        biased_logits = (
            router_logits + self.expert_bias.to(router_logits.dtype)
            if self.use_aux_free_bias
            else router_logits
        )

        topk_vals, topk_idx = torch.topk(biased_logits, k=self.top_k, dim=-1)
        topk_probs = router_probs.gather(dim=-1, index=topk_idx)
        topk_weights = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        # Dispatch fraction f_i normalized to sum to 1 across experts
        one_hot = F.one_hot(topk_idx, num_classes=self.n_experts).to(router_probs.dtype)
        dispatch_frac = one_hot.sum(dim=(0, 1)) / max(1.0, float(num_tokens * self.top_k))
        mean_prob = router_probs.mean(dim=0)
        aux_loss = self.compute_switch_aux_loss(dispatch_frac, mean_prob, self.alpha_aux)

        # Router z-loss for logit magnitude stability
        logsumexp = torch.logsumexp(router_logits, dim=-1)
        z_loss = self.alpha_z * (logsumexp * logsumexp).mean()

        if self.training and self.use_aux_free_bias:
            with torch.no_grad():
                target = 1.0 / float(self.n_experts)
                load_err = target - dispatch_frac.to(self.expert_bias.dtype)
                self.expert_bias.add_(self.bias_update_rate * load_err.sign())

        out = torch.zeros_like(flat_x)
        if energy_gate is not None:
            active_mask = energy_gate.reshape(-1) > 0.0
        else:
            active_mask = None

        for exp_id in range(self.n_experts):
            # Find (token_idx, slot_idx) routed to this expert
            hit_mask = topk_idx == exp_id
            if active_mask is not None:
                hit_mask = hit_mask & active_mask.unsqueeze(-1)
            tok_indices, k_indices = torch.where(hit_mask)
            if tok_indices.numel() == 0:
                continue
            exp_in = flat_x.index_select(0, tok_indices)
            exp_out = self.experts[exp_id](exp_in)
            w = topk_weights[tok_indices, k_indices].unsqueeze(-1).to(exp_out.dtype)
            out.index_add_(0, tok_indices, exp_out * w)

        stats = {
            "aux_loss": aux_loss,
            "z_loss": z_loss,
            "load_std": dispatch_frac.std(unbiased=False),
            "dispatch_frac": dispatch_frac.detach(),
        }
        return out.reshape(orig_shape), stats


class HybridBackboneBlock(nn.Module):
    """Single block containing RMSNorm + (GatedDeltaNet or GQA) + RMSNorm + Block-Sparse MoE."""

    def __init__(
        self,
        d_model: int,
        layer_type: str,
        n_heads: int,
        n_kv_heads: int,
        n_experts: int,
        top_k: int,
        expert_dim: int,
        alpha_aux: float = 0.01,
        alpha_z: float = 1e-3,
        linear_cls=nn.Linear,
    ):
        super().__init__()
        self.layer_type = layer_type
        self.norm1 = RMSNorm(d_model)
        if layer_type == "gqa":
            self.mixer = GroupedQueryAttention(
                d_model, n_heads, n_kv_heads, bias=False, linear_cls=linear_cls
            )
        elif layer_type == "deltanet":
            self.mixer = GatedDeltaNet(
                d_model, n_heads, d_model // n_heads, bias=False, linear_cls=linear_cls
            )
        else:
            raise ValueError(f"Unknown layer_type: {layer_type}")

        self.norm2 = RMSNorm(d_model)
        self.moe = FineGrainedSparseMoE(
            d_model=d_model,
            n_experts=n_experts,
            top_k=top_k,
            expert_dim=expert_dim,
            alpha_aux=alpha_aux,
            alpha_z=alpha_z,
            linear_cls=linear_cls,
        )

    def forward(
        self,
        x: torch.Tensor,
        pos_t: Optional[torch.Tensor] = None,
        pos_y: Optional[torch.Tensor] = None,
        pos_x: Optional[torch.Tensor] = None,
        state=None,
        energy_gate: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, object, Dict[str, torch.Tensor]]:
        h = self.norm1(x)
        if self.layer_type == "gqa":
            mixed, new_state, _ = self.mixer(h, pos_t=pos_t, pos_y=pos_y, pos_x=pos_x, kv_cache=state)
        else:
            mixed, new_state = self.mixer(h, state=state)
        x = x + mixed
        moe_out, stats = self.moe(self.norm2(x), energy_gate=energy_gate)
        x = x + moe_out
        return x, new_state, stats


class Hybrid3to1Stack(nn.Module):
    """Hybrid 3:1 sequence backbone: 3x GatedDeltaNet followed by 1x GQA per cycle."""

    def __init__(
        self,
        d_model: int,
        n_layers: int = 4,
        n_heads: int = 4,
        n_kv_heads: int = 1,
        n_experts: int = 4,
        top_k: int = 2,
        expert_dim: int = 128,
        alpha_aux: float = 0.01,
        alpha_z: float = 1e-3,
        linear_cls=nn.Linear,
    ):
        super().__init__()
        self.blocks = nn.ModuleList()
        for idx in range(n_layers):
            layer_type = "gqa" if (idx % 4 == 3) else "deltanet"
            self.blocks.append(
                HybridBackboneBlock(
                    d_model=d_model,
                    layer_type=layer_type,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    n_experts=n_experts,
                    top_k=top_k,
                    expert_dim=expert_dim,
                    alpha_aux=alpha_aux,
                    alpha_z=alpha_z,
                    linear_cls=linear_cls,
                )
            )
        self.final_norm = RMSNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        pos_t: Optional[torch.Tensor] = None,
        pos_y: Optional[torch.Tensor] = None,
        pos_x: Optional[torch.Tensor] = None,
        states: Optional[List[object]] = None,
        energy_gate: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[object], Dict[str, torch.Tensor]]:
        new_states: List[object] = []
        total_aux = torch.zeros((), device=x.device, dtype=x.dtype)
        total_z = torch.zeros((), device=x.device, dtype=x.dtype)
        for i, block in enumerate(self.blocks):
            st = states[i] if states is not None else None
            x, new_st, stats = block(
                x, pos_t=pos_t, pos_y=pos_y, pos_x=pos_x, state=st, energy_gate=energy_gate
            )
            new_states.append(new_st)
            total_aux = total_aux + stats["aux_loss"]
            total_z = total_z + stats["z_loss"]
        n = max(1, len(self.blocks))
        return self.final_norm(x), new_states, {
            "aux_loss": total_aux / n,
            "z_loss": total_z / n,
        }
