"""Unified OMNI-PEB Model combining all modality adapters, PEB living brain, 3-timescale synapses, and dual heads."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from omni_peb.backbone import Hybrid3to1Stack
from omni_peb.bitnet import BitLinear158, set_ternary_alpha, ternary_weight_stats
from omni_peb.config import OmniPebConfig
from omni_peb.heads import ParallelSlotDecoder, RectifiedFlowHead
from omni_peb.modalities import (
    AudioSlotCodec,
    ModalityID,
    SlotMetaHeader,
    SyncSlotEncoder,
    VisionDeltaEncoder,
)
from omni_peb.optim_math import audit_kv_cache_and_memory
from omni_peb.peb_brain import (
    FastWeightAssociativeMemory,
    LoopedReasoningCore,
    PredictiveCodingField,
)
from omni_peb.syncslot import (
    EOC_TOKEN,
    PAD_TOKEN,
    SLOT_SIZE,
    SelfCanonicalChecker,
    decode_slots,
    encode_syncslot,
)


class OmniPebModel(nn.Module):
    """Unified Tokenizer-Free Living-Brain Multimodal Model (`OMNI-Micro` / `OMNI-Nano`)."""

    def __init__(self, config: OmniPebConfig):
        super().__init__()
        self.config = config
        linear_cls = (
            (lambda i, o, bias=False: BitLinear158(i, o, bias=bias, act_quant=config.act_quant, ternary_alpha=config.ternary_alpha))
            if config.use_bitnet
            else nn.Linear
        )

        # Unified Typed-Slot encoders
        self.meta_header = SlotMetaHeader(config.d_model)
        self.slot_encoder = SyncSlotEncoder(
            d_model=config.d_model,
            vocab_size=config.vocab_size,
            slot_size=config.slot_size,
            byte_dim=config.byte_embed_dim,
        )
        self.audio_codec = AudioSlotCodec(
            d_model=config.d_model, frame_samples=config.audio_frame_samples
        )
        self.vision_encoder = VisionDeltaEncoder(
            d_model=config.d_model,
            patch_size=config.vision_patch_size,
            channels=config.vision_channels,
            tubelet_frames=config.tubelet_frames,
        )

        # PEB living brain (3-timescale synapses: W_core 1.58b + W_plastic + M_holo)
        self.peb_field = PredictiveCodingField(
            d_model=config.d_model,
            n_levels=config.peb_levels,
            settle_steps=config.peb_steps,
            step_size=config.peb_step_size,
            sparsity_lambda=config.peb_sparsity,
            eps_skip=config.peb_eps_skip,
        )
        self.fast_memory = FastWeightAssociativeMemory(
            d_model=config.d_model, mem_dim=config.fast_weight_dim
        )
        self.backbone = Hybrid3to1Stack(
            d_model=config.d_model,
            n_layers=config.n_layers,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            n_experts=config.n_experts,
            top_k=config.top_k,
            expert_dim=config.expert_dim,
            alpha_aux=config.alpha_aux,
            alpha_z=config.alpha_z,
            linear_cls=linear_cls,
        )
        self.reasoning_core = LoopedReasoningCore(
            self.backbone, d_model=config.d_model, default_k_max=config.k_max
        )

        # Dual output heads
        self.discrete_head = ParallelSlotDecoder(
            d_model=config.d_model,
            slot_size=config.slot_size,
            vocab_size=config.vocab_size,
        )
        self.flow_head = RectifiedFlowHead(
            d_model=config.d_model,
            out_dim=config.flow_dim,
            hidden_dim=max(64, config.d_model // 2),
            n_layers=config.flow_layers,
        )
        self.flow_target_proj = nn.Linear(config.d_model, config.flow_dim, bias=False)

    def encode_modality(
        self,
        modality: str = "text",
        slots: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        image: Optional[torch.Tensor] = None,
        video: Optional[torch.Tensor] = None,
        delta_tiles: Optional[Tuple[List, int, int]] = None,
        spatial_xy: Optional[torch.Tensor] = None,
        delta_t: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Maps any supported modality into unified Typed Slot vectors `[B, S, d_model]`."""
        mod_map = {
            "text": ModalityID.TEXT_CODE,
            "code": ModalityID.TEXT_CODE,
            "audio": ModalityID.AUDIO,
            "image": ModalityID.IMAGE_PATCH,
            "video": ModalityID.VIDEO_DELTA,
            "video_delta": ModalityID.VIDEO_DELTA,
            "action": ModalityID.ACTION_OS,
            "net": ModalityID.ACTION_NET,
            "untrusted_web": ModalityID.UNTRUSTED_WEB,
        }
        if modality not in mod_map:
            raise ValueError(f"Unsupported modality: {modality}")
        mod_id_val = int(mod_map[modality])

        if modality in ("text", "code", "action", "net", "untrusted_web"):
            assert slots is not None, f"`slots` tensor required for modality={modality}"
            z = self.slot_encoder(slots)
        elif modality == "audio":
            assert audio is not None, "`audio` tensor [B, S, frame_samples] required"
            z = self.audio_codec.encode(audio)
        elif modality == "image":
            assert image is not None, "`image` tensor [B, C, H, W] required"
            z, xy = self.vision_encoder.encode_image(image)
            spatial_xy = xy if spatial_xy is None else spatial_xy
        elif modality == "video":
            assert video is not None, "`video` tensor [B, T, C, H, W] required"
            z, xy = self.vision_encoder.encode_tubelet(video)
            spatial_xy = xy if spatial_xy is None else spatial_xy
        elif modality == "video_delta":
            assert delta_tiles is not None, "`delta_tiles=(records, H, W)` required"
            recs, fh, fw = delta_tiles
            dev = device if device is not None else next(self.parameters()).device
            z, xy = self.vision_encoder.encode_delta_tiles(recs, fh, fw, device=dev)
            spatial_xy = xy if spatial_xy is None else spatial_xy
        else:
            raise ValueError(modality)

        bsz, seq_len, _ = z.shape
        mod_ids = torch.full((bsz, seq_len), mod_id_val, device=z.device, dtype=torch.long)
        meta = self.meta_header(mod_ids, spatial_xy=spatial_xy, delta_t=delta_t)
        return z + meta, mod_ids, spatial_xy

    def forward(
        self,
        slots: Optional[torch.Tensor] = None,
        *,
        modality: str = "text",
        audio: Optional[torch.Tensor] = None,
        image: Optional[torch.Tensor] = None,
        video: Optional[torch.Tensor] = None,
        delta_tiles: Optional[Tuple[List, int, int]] = None,
        spatial_xy: Optional[torch.Tensor] = None,
        delta_t: Optional[torch.Tensor] = None,
        target_slots: Optional[torch.Tensor] = None,
        flow_targets: Optional[torch.Tensor] = None,
        k_max: Optional[int] = None,
        peb_steps: Optional[int] = None,
        enable_plastic_update: bool = False,
        return_flow: bool = False,
    ) -> Dict:
        z, mod_ids, xy = self.encode_modality(
            modality=modality,
            slots=slots,
            audio=audio,
            image=image,
            video=video,
            delta_tiles=delta_tiles,
            spatial_xy=spatial_xy,
            delta_t=delta_t,
        )
        # Predictive Coding Field equilibrium settling
        settled, peb_info = self.peb_field.settle(
            z, steps=peb_steps, enable_plastic_update=enable_plastic_update
        )
        # Fast-Weight associative memory recall
        mem_out, _ = self.fast_memory(settled)
        brain_in = settled + 0.25 * mem_out

        # Compute optional 3D spatial positions for RoPE
        pos_t = torch.arange(brain_in.shape[1], device=brain_in.device)
        if xy is not None:
            pos_t = pos_t.unsqueeze(0).expand(brain_in.shape[0], -1)
            pos_x = (xy[..., 0] * 64.0).round()
            pos_y = (xy[..., 1] * 64.0).round()
        else:
            pos_x = None
            pos_y = None

        # Looped Hybrid 3:1 Backbone
        h, loop_stats = self.reasoning_core(
            brain_in, pos_t=pos_t, pos_y=pos_y, pos_x=pos_x, k_max=k_max
        )

        logits = self.discrete_head(h)
        out: Dict = {
            "logits": logits,
            "hidden": h,
            "settled": settled,
            "modality_ids": mod_ids,
            "peb_info": peb_info,
            "aux_loss": loop_stats["aux_loss"],
            "z_loss": loop_stats["z_loss"],
            "mean_loops": float(loop_stats["mean_loops"].detach().item()),
        }

        if target_slots is not None:
            ce_loss, ce_stats = self.discrete_head.compute_loss_and_bpb(logits, target_slots)
            out["loss_ce"] = ce_loss
            out["bpb"] = ce_stats["bpb"]
            out["n_raw_bytes"] = ce_stats["n_raw_bytes"]
            out["loss_total"] = ce_loss + loop_stats["aux_loss"] + loop_stats["z_loss"]

        if return_flow or flow_targets is not None:
            tgt = (
                flow_targets
                if flow_targets is not None
                else self.flow_target_proj(z.detach())
            )
            out["loss_flow"] = self.flow_head.compute_loss(tgt, h)
            out["flow_sample"] = self.flow_head.sample_euler(h, steps=4)

        return out

    @torch.no_grad()
    def adapt_online(
        self,
        slots: torch.Tensor,
        n_passes: int = 6,
        eta: float = 0.08,
        gamma_decay: float = 0.01,
    ) -> List[float]:
        """Backprop-free online adaptation updating ONLY `W_plastic` and `M_holo`."""
        was_training = self.training
        self.eval()
        energies: List[float] = []
        z, _, _ = self.encode_modality(modality="text", slots=slots)
        for _ in range(n_passes):
            settled, info = self.peb_field.settle(
                z,
                steps=self.config.peb_steps,
                enable_plastic_update=True,
                eta=eta,
                gamma_decay=gamma_decay,
            )
            self.fast_memory.write_online(settled)
            energies.append(info["energy_final"])
        if was_training:
            self.train()
        return energies

    @torch.no_grad()
    def generate_bytes(
        self,
        prompt_bytes: bytes,
        max_new_slots: int = 8,
        temperature: float = 0.0,
        k_max: Optional[int] = None,
    ) -> Tuple[bytes, List[float]]:
        """Autoregressively generates SyncSlots and enforces self-canonical boundaries."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        prompt_slots = encode_syncslot(prompt_bytes)
        if prompt_slots.shape[0] == 0:
            prompt_slots = np.full((1, SLOT_SIZE), PAD_TOKEN, dtype=np.uint16)
            prompt_slots[0, 0] = ord(" ")
            prompt_slots[0, 1] = EOC_TOKEN

        seq = torch.from_numpy(prompt_slots.astype(np.int64)).unsqueeze(0).to(device)
        energies: List[float] = []
        generated: List[np.ndarray] = []

        for _ in range(max_new_slots):
            window = seq[:, -64:]
            out = self.forward(window, modality="text", k_max=k_max)
            energies.append(out["peb_info"]["energy_final"])
            last_logits = out["logits"][0, -1].clone()  # [M, V]
            last_logits[:, PAD_TOKEN] = -float("inf")
            if temperature <= 0.0:
                next_toks = last_logits.argmax(dim=-1)
            else:
                probs = torch.softmax(last_logits / temperature, dim=-1)
                next_toks = torch.multinomial(probs, num_samples=1).squeeze(-1)

            row = next_toks.cpu().numpy().astype(np.uint16)
            # Clean trailing tokens after first EOC/PAD
            for j in range(SLOT_SIZE):
                if row[j] >= EOC_TOKEN:
                    row[j] = EOC_TOKEN
                    row[j + 1 :] = PAD_TOKEN
                    break
            generated.append(row)
            seq = torch.cat(
                [seq, torch.from_numpy(row.astype(np.int64)).view(1, 1, SLOT_SIZE).to(device)],
                dim=1,
            )

        if was_training:
            self.train()

        if not generated:
            return b"", energies
        gen_arr = np.stack(generated, axis=0)
        # Enforce self-canonical SyncSlot rules on CPU
        if not SelfCanonicalChecker.is_canonical(gen_arr):
            gen_arr = SelfCanonicalChecker.recanonicalize(gen_arr)
        return decode_slots(gen_arr), energies

    def set_ternary_alpha(self, alpha: float) -> int:
        self.config.ternary_alpha = alpha
        return set_ternary_alpha(self, alpha)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameter_summary(self) -> Dict:
        stats = ternary_weight_stats(self)
        stats["name"] = self.config.name
        stats["total_params_int"] = self.count_parameters()
        return stats

    def memory_audit(self, seq_len: int = 1024, batch_size: int = 1) -> Dict[str, float]:
        return audit_kv_cache_and_memory(
            d_model=self.config.d_model,
            n_layers=self.config.n_layers,
            n_heads=self.config.n_heads,
            n_kv_heads=self.config.n_kv_heads,
            total_params=self.count_parameters(),
            seq_len=seq_len,
            batch_size=batch_size,
        )
