"""Unified Typed-Slot modality adapters: SyncSlot text/code, Causal 1D-Conv audio, 3D Tubelet/Delta-Tile vision, and binary Action slots."""

from __future__ import annotations

import struct
from enum import IntEnum
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from omni_peb.optim_math import SwiGLU
from omni_peb.syncslot import DeltaTileRecord, SLOT_SIZE, VOCAB_SIZE, encode_syncslot


class ModalityID(IntEnum):
    TEXT_CODE = 0
    AUDIO = 1
    IMAGE_PATCH = 2
    VIDEO_DELTA = 3
    ACTION_OS = 4
    ACTION_NET = 5
    UNTRUSTED_WEB = 6


NUM_MODALITIES = 7

# Native binary action opcodes
OP_MOUSE = 0x01
OP_KEYBOARD = 0x02
OP_PTY = 0x03
OP_NET_FETCH = 0x04
OP_BROWSER_USE = 0x05


class SlotMetaHeader(nn.Module):
    """Encodes `(Modality_ID, Spatial_XY, Delta_t)` metadata into a `d_model` bias vector."""

    def __init__(self, d_model: int, num_modalities: int = NUM_MODALITIES):
        super().__init__()
        self.mod_embed = nn.Embedding(num_modalities, d_model)
        self.cont_proj = nn.Linear(3, d_model, bias=False)

    def forward(
        self,
        modality_ids: torch.Tensor,
        spatial_xy: Optional[torch.Tensor] = None,
        delta_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            modality_ids: `[B, S]` int64
            spatial_xy: optional `[B, S, 2]` float normalized coords
            delta_t: optional `[B, S, 1]` float delta time in seconds
        """
        out = self.mod_embed(modality_ids.long())
        bsz, seq_len = modality_ids.shape
        if spatial_xy is None:
            spatial_xy = torch.zeros(bsz, seq_len, 2, device=out.device, dtype=out.dtype)
        if delta_t is None:
            delta_t = torch.zeros(bsz, seq_len, 1, device=out.device, dtype=out.dtype)
        cont = torch.cat([spatial_xy.to(out.dtype), delta_t.to(out.dtype)], dim=-1)
        return out + self.cont_proj(cont)


class SyncSlotEncoder(nn.Module):
    """Encodes `[B, S, 12]` uint16 slots via `Embedding(258, 64)` + pos embed + single SwiGLU."""

    def __init__(
        self,
        d_model: int,
        vocab_size: int = VOCAB_SIZE,
        slot_size: int = SLOT_SIZE,
        byte_dim: int = 64,
    ):
        super().__init__()
        self.slot_size = slot_size
        self.byte_embed = nn.Embedding(vocab_size, byte_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, 1, slot_size, byte_dim) * 0.02)
        flat_dim = slot_size * byte_dim
        self.proj = SwiGLU(flat_dim, d_model * 2, d_model, bias=False)

    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        x = self.byte_embed(slots.long()) + self.pos_embed.to(self.byte_embed.weight.dtype)
        x = x.flatten(-2)  # [B, S, M * byte_dim]
        return self.proj(x)


class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution using left-only padding."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int = 1):
        super().__init__()
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class AudioSlotCodec(nn.Module):
    """Lightweight Causal 1D-Conv audio encoder/decoder: 20ms (320 samples @ 16kHz) -> 1 Slot."""

    def __init__(self, d_model: int, frame_samples: int = 320, hidden_ch: int = 64):
        super().__init__()
        self.frame_samples = frame_samples
        self.enc_conv1 = CausalConv1d(1, hidden_ch, kernel_size=15, stride=4)  # 320 -> 77/80
        self.enc_conv2 = CausalConv1d(hidden_ch, hidden_ch * 2, kernel_size=9, stride=4)
        self.enc_pool = nn.AdaptiveAvgPool1d(1)
        self.enc_proj = nn.Linear(hidden_ch * 2, d_model)

        self.dec_proj = nn.Linear(d_model, hidden_ch * 20)
        self.dec_tconv1 = nn.ConvTranspose1d(hidden_ch, hidden_ch // 2, kernel_size=8, stride=4, padding=2)
        self.dec_tconv2 = nn.ConvTranspose1d(hidden_ch // 2, 1, kernel_size=8, stride=4, padding=2)
        self.hidden_ch = hidden_ch

    def encode(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Encodes `[B, S, frame_samples]` -> `[B, S, d_model]`."""
        bsz, seq_len, n_samp = waveforms.shape
        x = waveforms.reshape(bsz * seq_len, 1, n_samp)
        h = F.silu(self.enc_conv1(x))
        h = F.silu(self.enc_conv2(h))
        h = self.enc_pool(h).squeeze(-1)
        return self.enc_proj(h).view(bsz, seq_len, -1)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decodes `[B, S, d_model]` -> `[B, S, frame_samples]`."""
        bsz, seq_len, _ = latents.shape
        h = F.silu(self.dec_proj(latents)).view(bsz * seq_len, self.hidden_ch, 20)
        h = F.silu(self.dec_tconv1(h))
        y = torch.tanh(self.dec_tconv2(h))  # [B*S, 1, 320]
        if y.shape[-1] != self.frame_samples:
            y = F.interpolate(y, size=self.frame_samples, mode="linear", align_corners=False)
        return y.view(bsz, seq_len, self.frame_samples)


class VisionDeltaEncoder(nn.Module):
    """Encodes 16x16 image patches, 3D video tubelets, and sparse Delta-Tile changed patches."""

    def __init__(
        self,
        d_model: int,
        patch_size: int = 16,
        channels: int = 3,
        tubelet_frames: int = 2,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.channels = channels
        self.tubelet_frames = tubelet_frames
        patch_dim = channels * patch_size * patch_size
        self.patch_proj = nn.Linear(patch_dim, d_model)
        self.tubelet_proj = nn.Linear(patch_dim * tubelet_frames, d_model)
        self.coord_proj = nn.Linear(2, d_model, bias=False)

    def encode_image(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encodes `[B, C, H, W]` into `(slots [B, N, d_model], spatial_xy [B, N, 2])`."""
        bsz, c, h, w = image.shape
        p = self.patch_size
        # Pad if needed so arbitrary resolutions work cleanly
        pad_h = (p - h % p) % p
        pad_w = (p - w % p) % p
        if pad_h or pad_w:
            image = F.pad(image, (0, pad_w, 0, pad_h))
            _, _, h, w = image.shape
        nh, nw = h // p, w // p
        patches = image.unfold(2, p, p).unfold(3, p, p)  # [B, C, nh, nw, p, p]
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(bsz, nh * nw, c * p * p)
        slots = self.patch_proj(patches)

        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, nh, device=image.device, dtype=image.dtype),
            torch.linspace(0.0, 1.0, nw, device=image.device, dtype=image.dtype),
            indexing="ij",
        )
        xy = torch.stack([xx, yy], dim=-1).reshape(1, nh * nw, 2).expand(bsz, -1, -1)
        return slots + self.coord_proj(xy), xy

    def encode_tubelet(self, video: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encodes `[B, T, C, H, W]` into 3D tubelet slots."""
        bsz, t_frames, c, h, w = video.shape
        tf = self.tubelet_frames
        if t_frames < tf:
            video = F.pad(video, (0, 0, 0, 0, 0, 0, 0, tf - t_frames))
            t_frames = tf
        p = self.patch_size
        pad_h = (p - h % p) % p
        pad_w = (p - w % p) % p
        if pad_h or pad_w:
            video = F.pad(video, (0, pad_w, 0, pad_h))
            _, _, _, h, w = video.shape
        nh, nw = h // p, w // p
        n_tub = t_frames // tf
        v = video[:, : n_tub * tf].view(bsz, n_tub, tf, c, nh, p, nw, p)
        v = v.permute(0, 1, 4, 6, 2, 3, 5, 7).reshape(bsz, n_tub * nh * nw, tf * c * p * p)
        slots = self.tubelet_proj(v)

        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, nh, device=video.device, dtype=video.dtype),
            torch.linspace(0.0, 1.0, nw, device=video.device, dtype=video.dtype),
            indexing="ij",
        )
        xy = torch.stack([xx, yy], dim=-1).reshape(1, nh * nw, 2).repeat(1, n_tub, 1).expand(bsz, -1, -1)
        return slots + self.coord_proj(xy), xy

    def encode_delta_tiles(
        self,
        records: List[DeltaTileRecord],
        frame_h: int,
        frame_w: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encodes sparse changed Delta-Tiles from `DeltaTilePatcher` preserving `(x, y)`."""
        if not records:
            return (
                torch.zeros(1, 1, self.patch_proj.out_features, device=device, dtype=dtype),
                torch.zeros(1, 1, 2, device=device, dtype=dtype),
            )
        p = self.patch_size
        patches: List[torch.Tensor] = []
        coords: List[Tuple[float, float]] = []
        for rec in records:
            arr = rec.payload.astype(np.float32) / 255.0  # [th, tw, C]
            t = torch.from_numpy(arr).permute(2, 0, 1)  # [C, th, tw]
            if t.shape[1] != p or t.shape[2] != p:
                t = F.interpolate(t.unsqueeze(0), size=(p, p), mode="bilinear", align_corners=False).squeeze(0)
            patches.append(t.flatten())
            coords.append((rec.tile_x / max(1.0, float(frame_w)), rec.tile_y / max(1.0, float(frame_h))))
        patch_tensor = torch.stack(patches, dim=0).unsqueeze(0).to(device=device, dtype=dtype)
        xy = torch.tensor([coords], device=device, dtype=dtype)
        slots = self.patch_proj(patch_tensor) + self.coord_proj(xy)
        return slots, xy


class NativeActionCodec:
    """Binary packet codec for OS/Terminal/Web Native Action Slots (`0x01`..`0x05`)."""

    @staticmethod
    def pack_mouse(dx: int, dy: int, btn: int) -> bytes:
        dx_c = max(-32768, min(32767, int(dx)))
        dy_c = max(-32768, min(32767, int(dy)))
        return struct.pack("<BhhB", OP_MOUSE, dx_c, dy_c, int(btn) & 0xFF)

    @staticmethod
    def unpack_mouse(pkt: bytes) -> Tuple[int, int, int]:
        op, dx, dy, btn = struct.unpack_from("<BhhB", pkt, 0)
        if op != OP_MOUSE:
            raise ValueError(f"Expected OP_MOUSE (0x01), got {op:#x}")
        return dx, dy, btn

    @staticmethod
    def pack_keyboard(scancode: int, state: int) -> bytes:
        return struct.pack("<BHB", OP_KEYBOARD, int(scancode) & 0xFFFF, int(state) & 0xFF)

    @staticmethod
    def unpack_keyboard(pkt: bytes) -> Tuple[int, int]:
        op, scancode, state = struct.unpack_from("<BHB", pkt, 0)
        if op != OP_KEYBOARD:
            raise ValueError(f"Expected OP_KEYBOARD (0x02), got {op:#x}")
        return scancode, state

    @staticmethod
    def pack_pty(stdout: bytes, exit_code: int) -> bytes:
        return struct.pack("<BB", OP_PTY, int(exit_code) & 0xFF) + stdout

    @staticmethod
    def unpack_pty(pkt: bytes) -> Tuple[int, bytes]:
        op, exit_code = struct.unpack_from("<BB", pkt, 0)
        if op != OP_PTY:
            raise ValueError(f"Expected OP_PTY (0x03), got {op:#x}")
        return exit_code, pkt[2:]

    @staticmethod
    def pack_net_fetch(url_or_query: str) -> bytes:
        return bytes([OP_NET_FETCH]) + url_or_query.encode("utf-8")

    @staticmethod
    def pack_browser_action(action_bytes: bytes) -> bytes:
        return bytes([OP_BROWSER_USE]) + action_bytes

    @staticmethod
    def to_slots(pkt: bytes, modality: ModalityID = ModalityID.ACTION_OS) -> Tuple[np.ndarray, ModalityID]:
        slots = encode_syncslot(pkt)
        return slots, modality
