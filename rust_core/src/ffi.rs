//! Safe C-ABI FFI exports for zero-copy ctypes integration with Python.
//!
//! All entrypoints validate pointers/bounds and wrap execution in `catch_unwind`
//! so Rust panics never cross the C ABI boundary.

use crate::delta_tile::diff_frames;
use crate::syncslot::{
    decode_slots, encode_fixed_patch, encode_syncslot, encode_syncslot_scalar, SLOT_SIZE,
};
use crate::ternary::ternary_matmul_f32;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

#[no_mangle]
pub extern "C" fn omni_has_avx2() -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return 1;
        }
    }
    0
}

fn max_elems<T>(len: usize) -> bool {
    let sz = std::mem::size_of::<T>();
    if sz == 0 {
        return false;
    }
    len <= (isize::MAX as usize) / sz
}

/// Encodes `input[0..in_len]` into `[out_cap, 12]` u16 slots using SyncSlot (AVX2 or scalar).
/// Returns number of slots written, or negative error code (`-1` null, `-2` buffer too small, `-3` panic).
/// If `out_ptr` is null and `out_cap == 0`, returns the required slot count without writing.
///
/// # Safety
/// Caller must ensure `input_ptr` points to `in_len` valid bytes (if `in_len > 0`)
/// and `out_ptr` points to `out_cap * 12` writable `u16` values (if `out_ptr` is non-null).
#[no_mangle]
pub unsafe extern "C" fn omni_syncslot_encode(
    input_ptr: *const u8,
    in_len: usize,
    out_ptr: *mut u16,
    out_cap: usize,
    use_avx2: i32,
) -> isize {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if in_len == 0 {
            return 0isize;
        }
        if input_ptr.is_null() {
            return -1isize;
        }
        if !max_elems::<u8>(in_len) {
            return -2isize;
        }
        let data = slice::from_raw_parts(input_ptr, in_len);
        let slots = if use_avx2 != 0 {
            encode_syncslot(data)
        } else {
            encode_syncslot_scalar(data)
        };
        if out_ptr.is_null() {
            return isize::try_from(slots.len()).unwrap_or(-2);
        }
        if slots.len() > out_cap {
            return isize::try_from(slots.len()).map(|n| -n).unwrap_or(-2);
        }
        let Some(out_elems) = slots.len().checked_mul(SLOT_SIZE) else {
            return -2isize;
        };
        if !max_elems::<u16>(out_elems) {
            return -2isize;
        }
        let out_slice = slice::from_raw_parts_mut(out_ptr, out_elems);
        for (i, slot) in slots.iter().enumerate() {
            let base = i * SLOT_SIZE;
            out_slice[base..base + SLOT_SIZE].copy_from_slice(slot);
        }
        isize::try_from(slots.len()).unwrap_or(-2)
    }));
    res.unwrap_or(-3)
}

/// Encodes `input[0..in_len]` into fixed-size MegaByte `M=12` byte patches.
///
/// # Safety
/// Same safety contract as `omni_syncslot_encode`.
#[no_mangle]
pub unsafe extern "C" fn omni_syncslot_encode_fixed(
    input_ptr: *const u8,
    in_len: usize,
    out_ptr: *mut u16,
    out_cap: usize,
) -> isize {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if in_len == 0 {
            return 0isize;
        }
        if input_ptr.is_null() {
            return -1isize;
        }
        if !max_elems::<u8>(in_len) {
            return -2isize;
        }
        let data = slice::from_raw_parts(input_ptr, in_len);
        let slots = encode_fixed_patch(data);
        if out_ptr.is_null() {
            return isize::try_from(slots.len()).unwrap_or(-2);
        }
        if slots.len() > out_cap {
            return isize::try_from(slots.len()).map(|n| -n).unwrap_or(-2);
        }
        let Some(out_elems) = slots.len().checked_mul(SLOT_SIZE) else {
            return -2isize;
        };
        if !max_elems::<u16>(out_elems) {
            return -2isize;
        }
        let out_slice = slice::from_raw_parts_mut(out_ptr, out_elems);
        for (i, slot) in slots.iter().enumerate() {
            let base = i * SLOT_SIZE;
            out_slice[base..base + SLOT_SIZE].copy_from_slice(slot);
        }
        isize::try_from(slots.len()).unwrap_or(-2)
    }));
    res.unwrap_or(-3)
}

/// Decodes `[num_slots, 12]` u16 slots back to raw bytes.
/// Returns byte length written (or required length if `out_ptr` is null).
///
/// # Safety
/// Caller must ensure `slots_ptr` points to `num_slots * 12` readable `u16` elements
/// and `out_ptr` points to `out_cap` writable bytes (if non-null).
#[no_mangle]
pub unsafe extern "C" fn omni_syncslot_decode(
    slots_ptr: *const u16,
    num_slots: usize,
    out_ptr: *mut u8,
    out_cap: usize,
) -> isize {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if num_slots == 0 {
            return 0isize;
        }
        if slots_ptr.is_null() {
            return -1isize;
        }
        let Some(in_elems) = num_slots.checked_mul(SLOT_SIZE) else {
            return -2isize;
        };
        if !max_elems::<u16>(in_elems) || !max_elems::<u8>(out_cap) {
            return -2isize;
        }
        let raw = slice::from_raw_parts(slots_ptr, in_elems);
        let mut slots = Vec::with_capacity(num_slots);
        for &chunk in raw.as_chunks::<SLOT_SIZE>().0 {
            slots.push(chunk);
        }
        let decoded = decode_slots(&slots);
        if out_ptr.is_null() {
            return isize::try_from(decoded.len()).unwrap_or(-2);
        }
        if decoded.len() > out_cap {
            return isize::try_from(decoded.len()).map(|n| -n).unwrap_or(-2);
        }
        let out_slice = slice::from_raw_parts_mut(out_ptr, decoded.len());
        out_slice.copy_from_slice(&decoded);
        isize::try_from(decoded.len()).unwrap_or(-2)
    }));
    res.unwrap_or(-3)
}

/// Finds changed tiles between two HxWxC u8 frames.
/// Writes `(tile_x: u16, tile_y: u16)` into `out_coords` (2 x u16 per tile) and RMS into `out_rms`.
/// Returns number of changed tiles, or negative error code on failure.
///
/// # Safety
/// Caller must ensure frame pointers have length `height * width * channels` and output
/// buffers hold at least `max_tiles` entries.
#[no_mangle]
pub unsafe extern "C" fn omni_delta_tile_diff(
    prev_ptr: *const u8,
    curr_ptr: *const u8,
    height: usize,
    width: usize,
    channels: usize,
    tile_size: usize,
    eps: f32,
    out_coords: *mut u16,
    out_rms: *mut f32,
    max_tiles: usize,
) -> isize {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if prev_ptr.is_null() || curr_ptr.is_null() {
            return -1isize;
        }
        let Some(total) = height
            .checked_mul(width)
            .and_then(|v| v.checked_mul(channels))
        else {
            return -2isize;
        };
        if !max_elems::<u8>(total) {
            return -2isize;
        }
        let prev = slice::from_raw_parts(prev_ptr, total);
        let curr = slice::from_raw_parts(curr_ptr, total);
        let Ok(tiles) = diff_frames(prev, curr, height, width, channels, tile_size, eps) else {
            return -2isize;
        };
        if out_coords.is_null() || out_rms.is_null() {
            return isize::try_from(tiles.len()).unwrap_or(-2);
        }
        if tiles.len() > max_tiles {
            return isize::try_from(tiles.len()).map(|n| -n).unwrap_or(-2);
        }
        let Some(coord_elems) = tiles.len().checked_mul(2) else {
            return -2isize;
        };
        if !max_elems::<u16>(coord_elems) || !max_elems::<f32>(tiles.len()) {
            return -2isize;
        }
        let coords = slice::from_raw_parts_mut(out_coords, coord_elems);
        let rms = slice::from_raw_parts_mut(out_rms, tiles.len());
        for (i, t) in tiles.iter().enumerate() {
            coords[i * 2] = t.tile_x;
            coords[i * 2 + 1] = t.tile_y;
            rms[i] = t.rms_diff;
        }
        isize::try_from(tiles.len()).unwrap_or(-2)
    }));
    res.unwrap_or(-3)
}

/// Computes `out[m, n] = gamma * (x[m, k] @ W[n, k]^T)` using 2-bit packed ternary weights.
///
/// # Safety
/// Caller must ensure buffer lengths match `(m*k)`, `(n*ceil(k/4))`, and `(m*n)`.
#[no_mangle]
pub unsafe extern "C" fn omni_ternary_matmul_f32(
    x_ptr: *const f32,
    w_packed_ptr: *const u8,
    gamma: f32,
    m: usize,
    k: usize,
    n: usize,
    out_ptr: *mut f32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if x_ptr.is_null() || w_packed_ptr.is_null() || out_ptr.is_null() {
            return -1i32;
        }
        if m == 0 || k == 0 || n == 0 {
            return -2i32;
        }
        let row_bytes = k.div_ceil(4);
        let (Some(x_len), Some(w_len), Some(out_len)) =
            (m.checked_mul(k), n.checked_mul(row_bytes), m.checked_mul(n))
        else {
            return -2i32;
        };
        if !max_elems::<f32>(x_len) || !max_elems::<u8>(w_len) || !max_elems::<f32>(out_len) {
            return -2i32;
        }
        let x = slice::from_raw_parts(x_ptr, x_len);
        let w = slice::from_raw_parts(w_packed_ptr, w_len);
        let out = slice::from_raw_parts_mut(out_ptr, out_len);
        match ternary_matmul_f32(x, w, gamma, m, k, n, out) {
            Ok(()) => 0,
            Err(_) => -2,
        }
    }));
    res.unwrap_or(-3)
}
