"""Python bridge (ctypes zero-copy + pure-Python mirror) for SyncSlot, Delta-Tile, .oslot, and 1.58-bit kernels."""

from __future__ import annotations

import ctypes
import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

SLOT_SIZE = 12
EOC_TOKEN = 256
PAD_TOKEN = 257
VOCAB_SIZE = 258
CDC_MASK = 0x7
MIN_CDC_LEN = 4

OSLT_MAGIC = b"OSLT"
OSLT_VERSION = 1
OSLT_HEADER_SIZE = 24
OSLT_META_SIZE = 8

_WS_BYTES = frozenset(b" \n\r\t")
_CODE_DELIMS = frozenset(b"()[]{};,.:=+-*/<>!&|@#")
_TWO_BYTE_OPS = frozenset({b"->", b"==", b"!=", b"<=", b">=", b"::"})


def _build_gear_table(seed: int = 0x4F4D_4E49_5045_4231) -> List[int]:
    mask64 = (1 << 64) - 1
    state = seed
    table: List[int] = []
    for _ in range(256):
        state = (state + 0x9E37_79B9_7F4A_7C15) & mask64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & mask64
        z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & mask64
        table.append((z ^ (z >> 31)) & mask64)
    return table


GEAR_TABLE = _build_gear_table()


def _utf8_step(data: bytes, idx: int) -> int:
    b0 = data[idx]
    if b0 < 0x80:
        return 1
    rem = len(data) - idx
    if 0xC2 <= b0 <= 0xDF and rem >= 2:
        if 0x80 <= data[idx + 1] <= 0xBF:
            return 2
    elif 0xE0 <= b0 <= 0xEF and rem >= 3:
        b1, b2 = data[idx + 1], data[idx + 2]
        if 0x80 <= b1 <= 0xBF and 0x80 <= b2 <= 0xBF:
            if (b0 == 0xE0 and b1 < 0xA0) or (b0 == 0xED and b1 > 0x9F):
                return 1
            return 3
    elif 0xF0 <= b0 <= 0xF4 and rem >= 4:
        b1, b2, b3 = data[idx + 1], data[idx + 2], data[idx + 3]
        if 0x80 <= b1 <= 0xBF and 0x80 <= b2 <= 0xBF and 0x80 <= b3 <= 0xBF:
            if (b0 == 0xF0 and b1 < 0x90) or (b0 == 0xF4 and b1 > 0x8F):
                return 1
            return 4
    return 1


def _next_slot_end_py(data: bytes, start: int) -> int:
    n = len(data)
    max_end = min(n, start + SLOT_SIZE)
    i = start
    h = 0
    mask64 = (1 << 64) - 1
    while i < max_end:
        step = _utf8_step(data, i)
        if i + step > max_end:
            break
        if step == 1:
            b = data[i]
            if b in _WS_BYTES:
                if i > start:
                    return i + 1
                if b in (10, 13):  # \n or \r
                    return start + 1
                end = start + 1
                ws_cap = min(max_end, start + 4)
                while end < ws_cap and data[end] == b:
                    end += 1
                return end
            if b in _CODE_DELIMS:
                if i > start:
                    return i
                if start + 2 <= max_end and data[start : start + 2] in _TWO_BYTE_OPS:
                    return start + 2
                return start + 1
        for byte in data[i : i + step]:
            h = (((h << 1) & mask64) + GEAR_TABLE[byte]) & mask64
        i += step
        if (i - start) >= MIN_CDC_LEN and (h & CDC_MASK) == 0:
            return i
    if i == start and start < n:
        return start + 1
    return i


def _pack_slot_py(chunk: bytes) -> List[int]:
    slot = [PAD_TOKEN] * SLOT_SIZE
    m = min(len(chunk), SLOT_SIZE)
    for k in range(m):
        slot[k] = chunk[k]
    if m < SLOT_SIZE:
        slot[m] = EOC_TOKEN
    return slot


def _load_rust_lib() -> Optional[ctypes.CDLL]:
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "rust_core" / "target" / "release" / "libomni_rust_core.so",
        repo_root / "rust_core" / "target" / "debug" / "libomni_rust_core.so",
    ]
    for path in candidates:
        if path.exists():
            lib = ctypes.CDLL(str(path))
            lib.omni_has_avx2.restype = ctypes.c_int
            lib.omni_has_avx2.argtypes = []

            lib.omni_syncslot_encode.restype = ctypes.c_ssize_t
            lib.omni_syncslot_encode.argtypes = [
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.c_size_t,
                ctypes.c_int,
            ]
            lib.omni_syncslot_encode_fixed.restype = ctypes.c_ssize_t
            lib.omni_syncslot_encode_fixed.argtypes = [
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.c_size_t,
            ]
            lib.omni_syncslot_decode.restype = ctypes.c_ssize_t
            lib.omni_syncslot_decode.argtypes = [
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.c_size_t,
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            lib.omni_delta_tile_diff.restype = ctypes.c_ssize_t
            lib.omni_delta_tile_diff.argtypes = [
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_float,
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
            ]
            lib.omni_ternary_matmul_f32.restype = ctypes.c_int
            lib.omni_ternary_matmul_f32.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_float,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
            ]
            return lib
    return None


_RUST_LIB: Optional[ctypes.CDLL] = _load_rust_lib()


def has_rust_core() -> bool:
    return _RUST_LIB is not None


def has_avx2() -> bool:
    return bool(_RUST_LIB is not None and _RUST_LIB.omni_has_avx2() == 1)


def encode_syncslot(
    data: bytes | bytearray | memoryview,
    use_rust: bool = True,
    use_avx2: bool = True,
) -> np.ndarray:
    """Encodes raw bytes into rectangular `[num_slots, 12]` uint16 SyncSlots."""
    raw = bytes(data)
    if not raw:
        return np.zeros((0, SLOT_SIZE), dtype=np.uint16)

    if use_rust and _RUST_LIB is not None:
        cap = len(raw) + 1
        out = np.empty((cap, SLOT_SIZE), dtype=np.uint16)
        out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        written = _RUST_LIB.omni_syncslot_encode(
            raw, len(raw), out_ptr, cap, 1 if use_avx2 else 0
        )
        if written < 0:
            raise RuntimeError(f"omni_syncslot_encode failed with code {written}")
        return out[:written].copy()

    slots: List[List[int]] = []
    start = 0
    while start < len(raw):
        end = _next_slot_end_py(raw, start)
        slots.append(_pack_slot_py(raw[start:end]))
        start = end
    return np.asarray(slots, dtype=np.uint16)


def encode_fixed_patch(
    data: bytes | bytearray | memoryview,
    use_rust: bool = True,
) -> np.ndarray:
    """Encodes raw bytes into fixed-size MegaByte `M=12` patches."""
    raw = bytes(data)
    if not raw:
        return np.zeros((0, SLOT_SIZE), dtype=np.uint16)

    if use_rust and _RUST_LIB is not None:
        cap = (len(raw) + SLOT_SIZE - 1) // SLOT_SIZE
        out = np.empty((cap, SLOT_SIZE), dtype=np.uint16)
        out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        written = _RUST_LIB.omni_syncslot_encode_fixed(raw, len(raw), out_ptr, cap)
        if written < 0:
            raise RuntimeError(f"omni_syncslot_encode_fixed failed with code {written}")
        return out[:written].copy()

    slots = [
        _pack_slot_py(raw[i : i + SLOT_SIZE]) for i in range(0, len(raw), SLOT_SIZE)
    ]
    return np.asarray(slots, dtype=np.uint16)


def decode_slots(slots: np.ndarray, use_rust: bool = True) -> bytes:
    """Decodes `[num_slots, 12]` uint16 slots back into raw bytes losslessly."""
    arr = np.ascontiguousarray(slots, dtype=np.uint16)
    if arr.size == 0:
        return b""
    if arr.ndim != 2 or arr.shape[1] != SLOT_SIZE:
        raise ValueError(f"Expected shape [N, {SLOT_SIZE}], got {arr.shape}")

    if use_rust and _RUST_LIB is not None:
        cap = arr.shape[0] * SLOT_SIZE
        buf = ctypes.create_string_buffer(cap)
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        written = _RUST_LIB.omni_syncslot_decode(ptr, arr.shape[0], buf, cap)
        if written < 0:
            raise RuntimeError(f"omni_syncslot_decode failed with code {written}")
        return buf.raw[:written]

    out = bytearray()
    for row in arr:
        for tok in row:
            t = int(tok)
            if t >= EOC_TOKEN:
                break
            out.append(t)
    return bytes(out)


def check_utf8_slot_integrity(slots: np.ndarray) -> bool:
    """Returns True iff every slot independently decodes as valid UTF-8."""
    arr = np.asarray(slots, dtype=np.uint16)
    for row in arr:
        b = bytearray()
        for tok in row:
            t = int(tok)
            if t >= EOC_TOKEN:
                break
            b.append(t)
        try:
            b.decode("utf-8")
        except UnicodeDecodeError:
            return False
    return True


def rust_ternary_matmul(
    x: np.ndarray, w_packed_2bit: np.ndarray, gamma: float, k: int, n: int
) -> np.ndarray:
    """Invokes Rust AVX2 branchless 1.58-bit ternary matmul `gamma * x @ W^T`."""
    if _RUST_LIB is None:
        raise RuntimeError("Rust core shared library not loaded")
    x_c = np.ascontiguousarray(x, dtype=np.float32)
    w_c = np.ascontiguousarray(w_packed_2bit, dtype=np.uint8)
    m = x_c.shape[0]
    out = np.empty((m, n), dtype=np.float32)
    rc = _RUST_LIB.omni_ternary_matmul_f32(
        x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_float(gamma),
        m,
        k,
        n,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(f"omni_ternary_matmul_f32 failed with code {rc}")
    return out


@dataclass
class DeltaTileRecord:
    tile_x: int
    tile_y: int
    rms_diff: float
    payload: np.ndarray


class DeltaTilePatcher:
    """Emits only screen/video tiles whose RMS change exceeds `eps`."""

    def __init__(self, tile_size: int = 16, eps: float = 2.0, use_rust: bool = True):
        self.tile_size = tile_size
        self.eps = eps
        self.use_rust = use_rust

    def diff(self, prev: np.ndarray, curr: np.ndarray) -> Tuple[List[DeltaTileRecord], int]:
        """Returns `(changed_tiles, total_tiles)` for HxWxC uint8 frames."""
        p = np.ascontiguousarray(prev, dtype=np.uint8)
        c = np.ascontiguousarray(curr, dtype=np.uint8)
        if p.shape != c.shape or p.ndim != 3:
            raise ValueError(f"Expected matching HxWxC uint8 frames, got {p.shape} vs {c.shape}")
        h, w, ch = p.shape
        ts = self.tile_size
        ny = (h + ts - 1) // ts
        nx = (w + ts - 1) // ts
        total_tiles = ny * nx

        records: List[DeltaTileRecord] = []
        if self.use_rust and _RUST_LIB is not None:
            coords = np.empty((total_tiles, 2), dtype=np.uint16)
            rms = np.empty(total_tiles, dtype=np.float32)
            count = _RUST_LIB.omni_delta_tile_diff(
                p.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                h,
                w,
                ch,
                ts,
                ctypes.c_float(self.eps),
                coords.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                rms.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                total_tiles,
            )
            if count < 0:
                raise RuntimeError(f"omni_delta_tile_diff failed with code {count}")
            for i in range(count):
                tx = int(coords[i, 0])
                ty = int(coords[i, 1])
                patch = c[ty : min(ty + ts, h), tx : min(tx + ts, w), :].copy()
                records.append(DeltaTileRecord(tx, ty, float(rms[i]), patch))
            return records, total_tiles

        for ty in range(0, h, ts):
            for tx in range(0, w, ts):
                p_tile = p[ty : min(ty + ts, h), tx : min(tx + ts, w), :].astype(np.float32)
                c_tile = c[ty : min(ty + ts, h), tx : min(tx + ts, w), :].astype(np.float32)
                rms_val = float(np.sqrt(np.mean((c_tile - p_tile) ** 2)))
                if rms_val > self.eps:
                    records.append(
                        DeltaTileRecord(
                            tx,
                            ty,
                            rms_val,
                            c[ty : min(ty + ts, h), tx : min(tx + ts, w), :].copy(),
                        )
                    )
        return records, total_tiles


class OslotFile:
    """Writer/reader for binary `.oslot` memory-mapped containers."""

    @staticmethod
    def write(
        path: str | os.PathLike[str],
        slots: np.ndarray,
        meta: Optional[np.ndarray] = None,
    ) -> None:
        arr = np.ascontiguousarray(slots, dtype=np.uint16)
        if arr.ndim != 2 or arr.shape[1] != SLOT_SIZE:
            raise ValueError(f"Expected [N, {SLOT_SIZE}] uint16 array")
        num_slots = arr.shape[0]
        meta_offset = OSLT_HEADER_SIZE + num_slots * SLOT_SIZE * 2
        hdr = struct.pack(
            "<4sHHQQ", OSLT_MAGIC, OSLT_VERSION, SLOT_SIZE, num_slots, meta_offset
        )
        with open(path, "wb") as f:
            f.write(hdr)
            f.write(arr.tobytes())
            if meta is None:
                f.write(b"\x00" * (num_slots * OSLT_META_SIZE))
            else:
                meta_bytes = np.ascontiguousarray(meta, dtype=np.uint8).tobytes()
                if len(meta_bytes) != num_slots * OSLT_META_SIZE:
                    raise ValueError("meta must be [N, 8] uint8")
                f.write(meta_bytes)


class OslotMemmap:
    """Zero-copy memory-mapped reader for `.oslot` files."""

    def __init__(self, path: str | os.PathLike[str]):
        self._file = None
        self._mm = None
        self.slots = None
        self.meta = None
        self.num_slots = 0
        try:
            self._file = open(path, "rb")
            file_size = os.fstat(self._file.fileno()).st_size
            if file_size < OSLT_HEADER_SIZE:
                raise ValueError("Truncated or empty .oslot file")
            self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            magic, version, slot_size, num_slots, meta_offset = struct.unpack_from(
                "<4sHHQQ", self._mm, 0
            )
            if magic != OSLT_MAGIC or version != OSLT_VERSION or slot_size != SLOT_SIZE:
                raise ValueError("Invalid .oslot header")
            num_slots_i = int(num_slots)
            meta_offset_i = int(meta_offset)
            expected_meta_offset = OSLT_HEADER_SIZE + num_slots_i * SLOT_SIZE * 2
            expected_total = expected_meta_offset + num_slots_i * OSLT_META_SIZE
            if meta_offset_i != expected_meta_offset or file_size < expected_total:
                raise ValueError("Corrupted or truncated .oslot layout")
            self.num_slots = num_slots_i
            self.slots = np.frombuffer(
                self._mm,
                dtype="<u2",
                count=self.num_slots * SLOT_SIZE,
                offset=OSLT_HEADER_SIZE,
            ).reshape(self.num_slots, SLOT_SIZE)
            self.meta = np.frombuffer(
                self._mm,
                dtype=np.uint8,
                count=self.num_slots * OSLT_META_SIZE,
                offset=meta_offset_i,
            ).reshape(self.num_slots, OSLT_META_SIZE)
        except Exception:
            self.close()
            raise

    def __enter__(self) -> "OslotMemmap":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self.slots = None
        self.meta = None
        mm = getattr(self, "_mm", None)
        if mm is not None and not mm.closed:
            mm.close()
        self._mm = None
        f = getattr(self, "_file", None)
        if f is not None and not f.closed:
            f.close()
        self._file = None


class SelfCanonicalChecker:
    """Validates that generated slot boundaries match canonical SyncSlot rules."""

    @staticmethod
    def is_canonical(slots: Sequence[Sequence[int]]) -> bool:
        if len(slots) == 0:
            return True
        arr = np.asarray(slots, dtype=np.uint16)
        raw = decode_slots(arr)
        reencoded = encode_syncslot(raw)
        if reencoded.shape != arr.shape:
            return False
        return bool(np.array_equal(reencoded, arr))

    @staticmethod
    def recanonicalize(slots: Sequence[Sequence[int]]) -> np.ndarray:
        raw = decode_slots(np.asarray(slots, dtype=np.uint16))
        return encode_syncslot(raw)
