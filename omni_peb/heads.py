"""Dual output heads: Parallel Discrete Micro-Decoder (M=12 bytes) and Continuous Rectified Flow Head."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni_peb.optim_math import RMSNorm, SwiGLU, stable_cross_entropy
from omni_peb.syncslot import EOC_TOKEN, PAD_TOKEN, SLOT_SIZE, VOCAB_SIZE


class ParallelSlotDecoder(nn.Module):
    """Predicts all `M = 12` bytes of the next slot in parallel from hidden state `h_t`."""

    def __init__(
        self,
        d_model: int,
        slot_size: int = SLOT_SIZE,
        vocab_size: int = VOCAB_SIZE,
    ):
        super().__init__()
        self.slot_size = slot_size
        self.vocab_size = vocab_size
        self.slot_pos = nn.Parameter(torch.randn(1, 1, slot_size, d_model) * 0.02)
        self.norm = RMSNorm(d_model)
        self.refine = SwiGLU(d_model, d_model * 2, d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Maps `[B, S, d_model]` -> `[B, S, M, vocab_size]` logits."""
        expanded = h.unsqueeze(2) + self.slot_pos.to(h.dtype)  # [B, S, M, D]
        refined = self.norm(expanded + self.refine(expanded))
        return self.lm_head(refined)

    def compute_loss_and_bpb(
        self,
        logits: torch.Tensor,
        target_slots: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Computes stable Cross-Entropy and exact Bits-per-Byte (BPB) over target slots."""
        targets = target_slots.long()
        # Ignore PAD tokens (257); raw bytes (0..255) and <EOC> (256) are predicted.
        loss_ce = stable_cross_entropy(logits, targets, ignore_index=PAD_TOKEN, reduction="mean")

        with torch.no_grad():
            valid_mask = targets != PAD_TOKEN
            byte_mask = targets < EOC_TOKEN
            n_valid = max(1, int(valid_mask.sum().item()))
            n_raw_bytes = max(1, int(byte_mask.sum().item()))
            total_nats = float(loss_ce.detach().item()) * n_valid
            bpb = (total_nats / math.log(2.0)) / float(n_raw_bytes)
        return loss_ce, {
            "loss_ce": float(loss_ce.detach().item()),
            "bpb": bpb,
            "n_raw_bytes": float(n_raw_bytes),
        }


class AdaLNBlock(nn.Module):
    """Adaptive LayerNorm (FiLM) MLP block conditioned on `(tau, h_t)`."""

    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.ada = nn.Linear(cond_dim, dim * 3, bias=True)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(F.silu(cond)).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        h = self.fc2(F.silu(self.fc1(h)))
        return x + (1.0 + gate) * h


class RectifiedFlowHead(nn.Module):
    """4-layer AdaLN-MLP Continuous Rectified Flow Head for real-time audio/image/delta-tile synthesis.

    Flow matching:
        x_tau = tau * x_1 + (1 - tau) * x_0,   tau in [0, 1], x_0 ~ N(0, I)
        loss  = MSE(v_theta(x_tau, tau | h_t), x_1 - x_0)
    Sampling:
        2..4 Euler steps from x_0 ~ N(0, I) to x_1.
    """

    def __init__(
        self,
        d_model: int,
        out_dim: int = 64,
        hidden_dim: int = 128,
        n_layers: int = 4,
    ):
        super().__init__()
        self.d_model = d_model
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim

        self.in_proj = nn.Linear(out_dim, hidden_dim)
        self.cond_proj = nn.Linear(d_model, hidden_dim)
        self.tau_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [AdaLNBlock(hidden_dim, hidden_dim) for _ in range(n_layers)]
        )
        self.out_norm = RMSNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def predict_velocity(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        h_cond: torch.Tensor,
    ) -> torch.Tensor:
        """Predicts velocity `v_theta(x_tau, tau | h_cond)` with shape `[B, S, out_dim]`."""
        x = self.in_proj(x_tau)
        tau_in = tau.to(x.dtype).view(*x_tau.shape[:-1], 1)
        cond = self.cond_proj(h_cond) + self.tau_mlp(tau_in)
        for blk in self.blocks:
            x = blk(x, cond)
        return self.out_proj(self.out_norm(x))

    def compute_loss(
        self,
        x_target: torch.Tensor,
        h_cond: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_1 = x_target.to(h_cond.dtype)
        x_0 = torch.randn_like(x_1) if noise is None else noise.to(h_cond.dtype)
        tau = torch.rand(*x_1.shape[:-1], 1, device=x_1.device, dtype=x_1.dtype)
        x_tau = tau * x_1 + (1.0 - tau) * x_0
        target_v = x_1 - x_0
        pred_v = self.predict_velocity(x_tau, tau, h_cond)
        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def sample_euler(
        self,
        h_cond: torch.Tensor,
        steps: int = 4,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Generates continuous target vectors in `steps` (2..4) Euler integrations."""
        if seed is not None:
            gen = torch.Generator(device=h_cond.device).manual_seed(seed)
            x = torch.randn(*h_cond.shape[:-1], self.out_dim, generator=gen, device=h_cond.device, dtype=h_cond.dtype)
        else:
            x = torch.randn(*h_cond.shape[:-1], self.out_dim, device=h_cond.device, dtype=h_cond.dtype)
        dt = 1.0 / float(max(1, steps))
        for i in range(max(1, steps)):
            tau = torch.full((*h_cond.shape[:-1], 1), i * dt, device=h_cond.device, dtype=h_cond.dtype)
            v = self.predict_velocity(x, tau, h_cond)
            x = x + dt * v
        return x
