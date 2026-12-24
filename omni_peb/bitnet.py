"""BitNet 1.58-bit ({-1, 0, +1}) QAT Linear layer with STE and Gradual Ternary Annealing."""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BitLinear158(nn.Module):
    """Linear layer supporting full-precision warm-up annealing to 1.58-bit ternary weights.

    Quantization rule:
        gamma = mean(|W|) + eps
        W_q   = RoundClip(W / gamma, -1, 1) * gamma
        W_ste = W + (W_q - W).detach()
        W_eff = (1 - alpha) * W + alpha * W_ste
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        act_quant: bool = False,
        ternary_alpha: float = 0.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.act_quant = act_quant
        self.ternary_alpha = float(ternary_alpha)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def quantized_weight(self) -> tuple[torch.Tensor, torch.Tensor]:
        gamma = self.weight.abs().mean().clamp_min(1e-8)
        trits = torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0)
        return trits, gamma

    def effective_weight(self) -> torch.Tensor:
        if self.ternary_alpha <= 0.0:
            return self.weight
        trits, gamma = self.quantized_weight()
        w_q = trits * gamma
        w_ste = self.weight + (w_q - self.weight).detach()
        if self.ternary_alpha >= 1.0:
            return w_ste
        return (1.0 - self.ternary_alpha) * self.weight + self.ternary_alpha * w_ste

    def _quantize_act_int8(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        x_q = torch.clamp(torch.round(x / scale), -128.0, 127.0) * scale
        return x + (x_q - x).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.effective_weight()
        if self.act_quant and self.ternary_alpha > 0.0:
            x = self._quantize_act_int8(x)
        return F.linear(x, w.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)

    def pack_2bit(self) -> tuple[np.ndarray, float]:
        """Packs quantized weights row-wise into 2-bit SIMD codes (`00=0, 01=+1, 11=-1`)."""
        with torch.no_grad():
            trits_t, gamma_t = self.quantized_weight()
            trits = trits_t.cpu().numpy().astype(np.int8)
            gamma = float(gamma_t.item())
        n, k = trits.shape
        row_bytes = (k + 3) // 4
        packed = np.zeros((n, row_bytes), dtype=np.uint8)
        for col in range(k):
            t = trits[:, col]
            code = np.where(t == 1, 1, np.where(t == -1, 3, 0)).astype(np.uint8)
            packed[:, col // 4] |= code << ((col % 4) * 2)
        return packed, gamma


def set_ternary_alpha(model: nn.Module, alpha: float) -> int:
    """Sets gradual ternary annealing factor in [0, 1] across all BitLinear158 layers."""
    a = float(max(0.0, min(1.0, alpha)))
    count = 0
    for mod in model.modules():
        if isinstance(mod, BitLinear158):
            mod.ternary_alpha = a
            count += 1
    return count


def ternary_weight_stats(model: nn.Module) -> Dict[str, float]:
    """Computes exact FP32, BF16, 2-bit packed, and 5-trit (1.6-bit) weight sizes."""
    total_params = 0
    ternary_params = 0
    non_ternary_params = 0
    zero_trits = 0
    pos_trits = 0
    neg_trits = 0
    ternary_param_ids = set()

    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, BitLinear158):
                n = mod.weight.numel()
                ternary_params += n
                ternary_param_ids.add(id(mod.weight))
                trits, _ = mod.quantized_weight()
                zero_trits += int((trits == 0).sum().item())
                pos_trits += int((trits > 0).sum().item())
                neg_trits += int((trits < 0).sum().item())

        for p in model.parameters():
            n = p.numel()
            total_params += n
            if id(p) not in ternary_param_ids:
                non_ternary_params += n

    fp32_bytes = total_params * 4
    bf16_bytes = total_params * 2
    # Non-ternary parameters (embeddings, norms, heads) stay BF16.
    packed_2bit_bytes = non_ternary_params * 2 + (ternary_params + 3) // 4
    packed_5trit_bytes = non_ternary_params * 2 + (ternary_params + 4) // 5
    theoretical_158_bytes = non_ternary_params * 2 + ternary_params * 1.58496 / 8.0

    denom = max(1, ternary_params)
    return {
        "total_params": float(total_params),
        "ternary_params": float(ternary_params),
        "non_ternary_params": float(non_ternary_params),
        "ternary_fraction": round(ternary_params / max(1, total_params), 4),
        "zero_frac": round(zero_trits / denom, 4),
        "pos_frac": round(pos_trits / denom, 4),
        "neg_frac": round(neg_trits / denom, 4),
        "fp32_mb": round(fp32_bytes / (1024.0 * 1024.0), 4),
        "bf16_mb": round(bf16_bytes / (1024.0 * 1024.0), 4),
        "packed_2bit_mb": round(packed_2bit_bytes / (1024.0 * 1024.0), 4),
        "packed_5trit_mb": round(packed_5trit_bytes / (1024.0 * 1024.0), 4),
        "theoretical_158_mb": round(theoretical_158_bytes / (1024.0 * 1024.0), 4),
        "compression_vs_bf16_x": round(bf16_bytes / max(1, packed_5trit_bytes), 2),
        "compression_vs_fp32_x": round(fp32_bytes / max(1, packed_5trit_bytes), 2),
    }
