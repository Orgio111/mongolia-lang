"""M3 Integration Tests: PEB equilibrium settling, backprop-free plasticity, all modalities, and OMNI-Nano audit."""

from __future__ import annotations

import importlib.util as _mn_ilu
import unittest as _mn_unittest
if any(_mn_ilu.find_spec(m) is None for m in ('torch', 'numpy')):
    raise _mn_unittest.SkipTest('requires optional torch/numpy')

import numpy as np
import torch

from omni_peb.config import OmniPebConfig
from omni_peb.modalities import AudioSlotCodec, NativeActionCodec
from omni_peb.model import OmniPebModel
from omni_peb.syncslot import DeltaTilePatcher, encode_syncslot


def test_peb_energy_strictly_decreases():
    torch.manual_seed(42)
    cfg = OmniPebConfig.micro()
    model = OmniPebModel(cfg)
    z = torch.randn(2, 6, cfg.d_model)
    settled, info = model.peb_field.settle(z, steps=5)
    assert settled.shape == z.shape
    curve = info["energy_curve"]
    assert len(curve) >= 2
    assert info["energy_final"] < info["energy_init"], f"Energy did not decrease: {curve}"
    for i in range(1, len(curve)):
        assert curve[i] <= curve[i - 1] + 1e-6


def test_backprop_free_plastic_and_fast_weight_adaptation():
    torch.manual_seed(7)
    cfg = OmniPebConfig.micro()
    model = OmniPebModel(cfg)
    # Freeze all trainable weights completely (no backprop!)
    for p in model.parameters():
        p.requires_grad_(False)

    model.peb_field.reset_plasticity()
    model.fast_memory.reset_memory()
    novel_text = "Шинэ дүрэм: альфа_гурвал = (бета + гамма) * 3;".encode("utf-8")
    slots = torch.from_numpy(encode_syncslot(novel_text).astype(np.int64)).unsqueeze(0)

    energies = model.adapt_online(slots, n_passes=8, eta=0.25, gamma_decay=0.005)
    assert len(energies) == 8
    assert energies[-1] < energies[0], f"Expected local plasticity energy drop, got {energies}"
    assert model.peb_field.plastic_norm() > 0.0
    assert model.fast_memory.memory.norm().item() > 0.0


def test_all_modalities_single_forward_and_dual_heads():
    torch.manual_seed(11)
    cfg = OmniPebConfig.micro()
    model = OmniPebModel(cfg)
    model.eval()

    # 1. Text / Mongolian Cyrillic + Code
    txt_slots = torch.from_numpy(
        encode_syncslot("Монгол код: fn main() { print(1); }".encode("utf-8")).astype(np.int64)
    ).unsqueeze(0)
    out_txt = model(txt_slots, modality="text", target_slots=txt_slots, return_flow=True)
    assert out_txt["logits"].shape == (1, txt_slots.shape[1], cfg.slot_size, cfg.vocab_size)
    assert torch.isfinite(out_txt["loss_ce"]) and out_txt["bpb"] > 0.0
    assert torch.isfinite(out_txt["loss_flow"])
    assert out_txt["flow_sample"].shape == (1, txt_slots.shape[1], cfg.flow_dim)

    # 2. Code
    out_code = model(txt_slots, modality="code", k_max=2)
    assert out_code["logits"].shape[:2] == txt_slots.shape[:2]

    # 3. Audio (20ms frames @ 16kHz = 320 samples)
    audio = torch.randn(1, 4, cfg.audio_frame_samples)
    out_aud = model(modality="audio", audio=audio, return_flow=True)
    assert out_aud["logits"].shape == (1, 4, cfg.slot_size, cfg.vocab_size)
    recon = model.audio_codec.decode(out_aud["hidden"])
    assert recon.shape == audio.shape

    # 4. Image (16x16 patches from 64x64)
    img = torch.randn(1, 3, 64, 64)
    out_img = model(modality="image", image=img)
    assert out_img["logits"].shape == (1, 16, cfg.slot_size, cfg.vocab_size)

    # 5. Video 3D Tubelet
    vid = torch.randn(1, 4, 3, 32, 32)
    out_vid = model(modality="video", video=vid)
    assert out_vid["logits"].shape == (1, 8, cfg.slot_size, cfg.vocab_size)

    # 6. Video Delta-Tile (changed screen tiles only)
    prev = np.full((64, 64, 3), 20, dtype=np.uint8)
    curr = prev.copy()
    curr[0:16, 16:32, :] = 220
    recs, _ = DeltaTilePatcher(tile_size=16, eps=2.0).diff(prev, curr)
    out_dt = model(modality="video_delta", delta_tiles=(recs, 64, 64))
    assert out_dt["logits"].shape == (1, len(recs), cfg.slot_size, cfg.vocab_size)

    # 7. Native Action Slots (0x01 Mouse, 0x02 Keyboard, 0x03 PTY) + UNTRUSTED_WEB
    mouse = NativeActionCodec.pack_mouse(-12, 34, 1)
    assert NativeActionCodec.unpack_mouse(mouse) == (-12, 34, 1)
    kb = NativeActionCodec.pack_keyboard(0x1E, 1)
    assert NativeActionCodec.unpack_keyboard(kb) == (0x1E, 1)
    pty = NativeActionCodec.pack_pty(b"ok\n", 0)
    assert NativeActionCodec.unpack_pty(pty) == (0, b"ok\n")
    act_slots, _ = NativeActionCodec.to_slots(pty)
    act_t = torch.from_numpy(act_slots.astype(np.int64)).unsqueeze(0)
    out_act = model(act_t, modality="action", k_max=4)
    out_web = model(act_t, modality="untrusted_web", k_max=2)
    assert out_act["logits"].shape == out_web["logits"].shape
    assert (out_web["modality_ids"] == 6).all()


def test_omni_nano_instantiation_and_rtx4050_budget():
    cfg = OmniPebConfig.nano(use_bitnet=True)
    model = OmniPebModel(cfg)
    n_params = model.count_parameters()
    assert 15_000_000 <= n_params <= 26_000_000, f"OMNI-Nano params out of band: {n_params}"

    audit = model.memory_audit(seq_len=1024, batch_size=1)
    assert audit["fits_5gb_vram"] == 1.0, f"OMNI-Nano exceeds 5GB VRAM audit: {audit}"

    # Verify real forward + backward on OMNI-Nano (small batch for CPU speed)
    slots = torch.from_numpy(encode_syncslot(b"fn nano() { return 1; }").astype(np.int64)).unsqueeze(0)
    out = model(slots, target_slots=slots, k_max=1, peb_steps=1)
    assert torch.isfinite(out["loss_total"])
    out["loss_total"].backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters())
    assert has_grad
