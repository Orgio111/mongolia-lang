"""Tests for SyncSlot, Delta-Tile, .oslot mmap, and Rust 1.58-bit ternary kernel."""

from __future__ import annotations

import importlib.util as _mn_ilu
import unittest as _mn_unittest
if any(_mn_ilu.find_spec(m) is None for m in ('numpy', 'pytest')):
    raise _mn_unittest.SkipTest('requires optional numpy/pytest')

import os
import tempfile
import numpy as np
import pytest

from omni_peb.syncslot import (
    SLOT_SIZE,
    EOC_TOKEN,
    PAD_TOKEN,
    DeltaTilePatcher,
    OslotFile,
    OslotMemmap,
    SelfCanonicalChecker,
    check_utf8_slot_integrity,
    decode_slots,
    encode_fixed_patch,
    encode_syncslot,
    has_avx2,
    has_rust_core,
    rust_ternary_matmul,
)


def _pack_2bit_py(w_trit: np.ndarray) -> np.ndarray:
    n, k = w_trit.shape
    row_bytes = (k + 3) // 4
    out = np.zeros((n, row_bytes), dtype=np.uint8)
    for r in range(n):
        for c in range(k):
            t = int(w_trit[r, c])
            code = 1 if t == 1 else (3 if t == -1 else 0)
            out[r, c // 4] |= code << ((c % 4) * 2)
    return out


def test_rust_core_loaded_and_avx2():
    assert has_rust_core(), "libomni_rust_core.so should be built in release mode"
    assert has_avx2(), "This Xeon VM exposes AVX2"


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"x",
        b"Hello, OMNI-PEB! Tokenizer-free architecture 2026.",
        "Сайн байна уу, Монгол Улс! Кирилл үсэг 0xD0/0xD1 заагаар хэзээ ч тасрахгүй.".encode("utf-8"),
        "функц тооцоолох(жин: Тензор<бодит64, [4, 4]>) -> бодит64 { буцаах 3.14; }".encode("utf-8"),
        "def foo(a: int, b: int) -> int:\n    return (a + b) * 2  # == != <= >= ::".encode("utf-8"),
        "🚀🔥🧠🇲🇳✨👨‍👩‍👧‍👦 CJK漢字 + Монгол + Code!".encode("utf-8"),
        bytes(range(256)),
        b"\x00\x00\xff\xd0\xd1\x80\xc2\x00\xfe\xf0\x9f\x9a\x80\xaa",
    ],
)
def test_roundtrip_and_rust_python_exact_parity(payload: bytes):
    s_avx = encode_syncslot(payload, use_rust=True, use_avx2=True)
    s_scalar = encode_syncslot(payload, use_rust=True, use_avx2=False)
    s_py = encode_syncslot(payload, use_rust=False)

    assert s_avx.shape[1] == SLOT_SIZE
    assert np.array_equal(s_avx, s_scalar), "AVX2 != scalar"
    assert np.array_equal(s_avx, s_py), "Rust != Python fallback"
    assert decode_slots(s_avx, use_rust=True) == payload
    assert decode_slots(s_py, use_rust=False) == payload

    f_rust = encode_fixed_patch(payload, use_rust=True)
    f_py = encode_fixed_patch(payload, use_rust=False)
    assert np.array_equal(f_rust, f_py)
    assert decode_slots(f_rust) == payload

    # Verify UTF-8 integrity for all valid UTF-8 inputs
    try:
        payload.decode("utf-8")
        is_valid_utf8 = True
    except UnicodeDecodeError:
        is_valid_utf8 = False
    if is_valid_utf8:
        assert check_utf8_slot_integrity(s_avx), "UTF-8 character split inside SyncSlot!"
        assert SelfCanonicalChecker.is_canonical(s_avx)


def test_random_binary_100_buffers():
    rng = np.random.default_rng(2026)
    for _ in range(100):
        n = int(rng.integers(0, 512))
        raw = rng.integers(0, 256, size=n, dtype=np.uint8).tobytes()
        s_rust = encode_syncslot(raw, use_rust=True, use_avx2=True)
        s_py = encode_syncslot(raw, use_rust=False)
        assert np.array_equal(s_rust, s_py)
        assert decode_slots(s_rust) == raw
        assert np.all(s_rust <= PAD_TOKEN)
        # Ensure <PAD> only appears after <EOC>
        for row in s_rust:
            eocs = np.where(row == EOC_TOKEN)[0]
            if len(eocs) > 0:
                e = int(eocs[0])
                assert np.all(row[:e] < EOC_TOKEN)
                assert np.all(row[e + 1 :] == PAD_TOKEN)


def test_shift_invariance():
    body = b"mn_tensor_engine_abcdefghijklmnopqrstuvwxyz_0123456789_omega_delta_sigma_phi"
    prefixed = b"ZZ " + body
    a = {tuple(r.tolist()) for r in encode_syncslot(body)}
    b = {tuple(r.tolist()) for r in encode_syncslot(prefixed)}
    overlap = len(a & b)
    assert overlap >= len(a) // 2, f"Expected shift-invariant resync, got {overlap}/{len(a)}"


def test_oslot_mmap_roundtrip():
    text = "Монгол хэл + Rust код: fn main() { let x = 1; }\n" * 10
    slots = encode_syncslot(text.encode("utf-8"))
    meta = np.zeros((slots.shape[0], 8), dtype=np.uint8)
    meta[:, 0] = 3  # modality_id
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "corpus.oslot")
        OslotFile.write(path, slots, meta)
        with OslotMemmap(path) as mm:
            assert mm.num_slots == slots.shape[0]
            assert np.array_equal(mm.slots, slots)
            assert np.array_equal(mm.meta, meta)
            assert decode_slots(mm.slots) == text.encode("utf-8")


def test_delta_tile_compression_10x_to_50x():
    h, w, c, ts = 128, 128, 3, 16  # 64 tiles total
    prev = np.full((h, w, c), 30, dtype=np.uint8)
    curr = prev.copy()
    # Change only 2 tiles (cursor blink + button highlight)
    curr[16:24, 32:40, :] = 240
    curr[80:90, 96:106, 1] = 200

    p_rust = DeltaTilePatcher(tile_size=ts, eps=2.0, use_rust=True)
    p_py = DeltaTilePatcher(tile_size=ts, eps=2.0, use_rust=False)
    rec_r, total_r = p_rust.diff(prev, curr)
    rec_p, total_p = p_py.diff(prev, curr)

    assert total_r == 64 and total_p == 64
    assert len(rec_r) == 2 and len(rec_p) == 2
    compression = total_r / len(rec_r)
    assert 10.0 <= compression <= 50.0, f"Unexpected compression ratio: {compression}"
    assert [(r.tile_x, r.tile_y) for r in rec_r] == [(r.tile_x, r.tile_y) for r in rec_p]


def test_rust_ternary_matmul_parity():
    rng = np.random.default_rng(42)
    m, k, n = 8, 97, 33
    gamma = 0.41
    x = rng.standard_normal((m, k), dtype=np.float32)
    w_trit = rng.integers(-1, 2, size=(n, k), dtype=np.int8)
    w_packed = _pack_2bit_py(w_trit)
    out_rust = rust_ternary_matmul(x, w_packed, gamma, k, n)
    out_ref = gamma * (x @ w_trit.astype(np.float32).T)
    max_err = float(np.max(np.abs(out_rust - out_ref)))
    assert max_err < 1e-5, f"max_err={max_err}"


def test_oslot_memmap_rejects_corrupted_and_empty_files():
    import struct

    with tempfile.TemporaryDirectory() as tmp:
        empty = os.path.join(tmp, "empty.oslot")
        with open(empty, "wb"):
            pass
        with pytest.raises(ValueError, match="Truncated|empty"):
            OslotMemmap(empty)

        bad_magic = os.path.join(tmp, "bad_magic.oslot")
        with open(bad_magic, "wb") as f:
            f.write(struct.pack("<4sHHQQ", b"NOPE", 1, 12, 0, 24))
        with pytest.raises(ValueError, match="Invalid"):
            OslotMemmap(bad_magic)

        bad_offset = os.path.join(tmp, "bad_offset.oslot")
        with open(bad_offset, "wb") as f:
            f.write(struct.pack("<4sHHQQ", b"OSLT", 1, 12, 1, 999))
            f.write(b"\x00" * (12 * 2 + 8))
        with pytest.raises(ValueError, match="Corrupted|truncated"):
            OslotMemmap(bad_offset)

        trunc = os.path.join(tmp, "trunc.oslot")
        with open(trunc, "wb") as f:
            f.write(struct.pack("<4sHHQQ", b"OSLT", 1, 12, 2, 24 + 2 * 12 * 2))
            f.write(b"\x00" * 4)
        with pytest.raises(ValueError, match="Corrupted|truncated"):
            OslotMemmap(trunc)
