"""Configuration dataclasses and presets (OMNI-Micro, OMNI-Nano) for OMNI-PEB."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict


@dataclass
class OmniPebConfig:
    name: str = "omni-micro"
    vocab_size: int = 258
    slot_size: int = 12
    byte_embed_dim: int = 64
    d_model: int = 160
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 1
    n_experts: int = 4
    top_k: int = 2
    expert_dim: int = 128
    peb_levels: int = 3
    peb_steps: int = 3
    peb_step_size: float = 0.25
    peb_sparsity: float = 0.01
    peb_eps_skip: float = 1e-3
    k_max: int = 2
    k_max_reasoning: int = 8
    use_bitnet: bool = True
    ternary_alpha: float = 0.0
    act_quant: bool = False
    audio_frame_samples: int = 320  # 20ms @ 16kHz
    vision_patch_size: int = 16
    vision_channels: int = 3
    tubelet_frames: int = 2
    flow_dim: int = 64
    flow_layers: int = 4
    alpha_aux: float = 0.01
    alpha_z: float = 1e-3
    fast_weight_dim: int = 64

    @classmethod
    def micro(cls, use_bitnet: bool = True) -> "OmniPebConfig":
        """~1.9M param CPU-friendly configuration for fast real convergence & ablations."""
        return cls(
            name="omni-micro",
            d_model=160,
            n_layers=4,
            n_heads=4,
            n_kv_heads=1,
            n_experts=4,
            top_k=2,
            expert_dim=128,
            peb_levels=3,
            peb_steps=3,
            k_max=2,
            k_max_reasoning=4,
            use_bitnet=use_bitnet,
            flow_dim=64,
            flow_layers=4,
            fast_weight_dim=48,
        )

    @classmethod
    def nano(cls, use_bitnet: bool = True) -> "OmniPebConfig":
        """~20M param target architecture sized for RTX 4050 <= 5 GB VRAM."""
        return cls(
            name="omni-nano",
            d_model=512,
            n_layers=4,
            n_heads=8,
            n_kv_heads=2,
            n_experts=8,
            top_k=2,
            expert_dim=192,
            peb_levels=3,
            peb_steps=4,
            k_max=2,
            k_max_reasoning=8,
            use_bitnet=use_bitnet,
            flow_dim=128,
            flow_layers=4,
            fast_weight_dim=64,
        )

    def to_dict(self) -> Dict:
        return asdict(self)
