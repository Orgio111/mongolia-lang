#![no_main]

use libfuzzer_sys::fuzz_target;
use omni_rust_core::{
    ffi::{
        omni_delta_tile_diff, omni_syncslot_decode, omni_syncslot_encode,
        omni_ternary_matmul_f32_checked,
    },
    syncslot::SLOT_SIZE,
};

fuzz_target!(|bytes: &[u8]| {
    if bytes.len() < 4 || bytes.len() > 4096 {
        return;
    }
    let payload = &bytes[4..];
    let slot_cap = payload.len().saturating_add(4);
    let mut slots = vec![0u16; slot_cap * SLOT_SIZE];
    // SAFETY: valid aligned slices with matching slot count (slot_cap * SLOT_SIZE u16s).
    let enc = unsafe {
        omni_syncslot_encode(
            payload.as_ptr(),
            payload.len(),
            slots.as_mut_ptr(),
            slot_cap,
            (bytes[0] & 1) as i32,
        )
    };
    if enc > 0 {
        let mut decoded = vec![0u8; payload.len().saturating_add(SLOT_SIZE * 2)];
        // SAFETY: valid aligned output buffer.
        let _ = unsafe {
            omni_syncslot_decode(
                slots.as_ptr(),
                enc as usize,
                decoded.as_mut_ptr(),
                decoded.len(),
            )
        };
    }

    let h = ((bytes[1] as usize) % 8).max(1);
    let w = ((bytes[2] as usize) % 8).max(1);
    let tile = ((bytes[3] as usize) % 4).max(1);
    let img_len = h * w * 3;
    let prev = vec![bytes[0]; img_len];
    let curr = vec![bytes[1]; img_len];
    let mut coords = vec![0u16; 64 * 2];
    let mut rms = vec![0.0f32; 64];
    // SAFETY: valid aligned slices sized h*w*3 and 64 tile outputs.
    let _ = unsafe {
        omni_delta_tile_diff(
            prev.as_ptr(),
            curr.as_ptr(),
            h,
            w,
            3,
            tile,
            0.01,
            coords.as_mut_ptr(),
            rms.as_mut_ptr(),
            64,
        )
    };

    let m = ((bytes[0] as usize) % 4).max(1);
    let k = ((bytes[1] as usize) % 8).max(1);
    let n = ((bytes[2] as usize) % 4).max(1);
    let x = vec![0.5f32; m * k];
    let w_packed = vec![0x55u8; n * k.div_ceil(4)];
    let mut out = vec![0.0f32; m * n];
    // SAFETY: valid aligned slices with matching capacity and row-padded ternary weights.
    let _ = unsafe {
        omni_ternary_matmul_f32_checked(
            x.as_ptr(),
            w_packed.as_ptr(),
            1.0,
            m,
            k,
            n,
            out.as_mut_ptr(),
            out.len(),
        )
    };
});
