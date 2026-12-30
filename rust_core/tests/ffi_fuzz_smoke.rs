//! Deterministic stable-Rust 500-mutation PRNG smoke harness for omni_rust_core FFI (G02).

use omni_rust_core::{
    ffi::{
        omni_delta_tile_diff, omni_syncslot_decode, omni_syncslot_encode,
        omni_ternary_matmul_f32_checked,
    },
    syncslot::SLOT_SIZE,
};

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

#[test]
fn ffi_fuzz_smoke_500_mutations_zero_panics() {
    let mut rng = XorShift64(0x9a11_ff10_0034_cafe);
    for _ in 0..500 {
        let len = (rng.next() % 128) as usize;
        let payload: Vec<u8> = (0..len).map(|_| (rng.next() & 0xff) as u8).collect();
        let slot_cap = len.saturating_add(4);
        let mut slots = vec![0u16; slot_cap * SLOT_SIZE];
        // SAFETY: properly aligned slices with slot_cap * SLOT_SIZE u16s.
        let enc = unsafe {
            omni_syncslot_encode(
                payload.as_ptr(),
                payload.len(),
                slots.as_mut_ptr(),
                slot_cap,
                (rng.next() & 1) as i32,
            )
        };
        if enc > 0 {
            let mut decoded = vec![0u8; len.saturating_add(SLOT_SIZE * 2)];
            // SAFETY: properly aligned output buffer.
            let dec = unsafe {
                omni_syncslot_decode(
                    slots.as_ptr(),
                    enc as usize,
                    decoded.as_mut_ptr(),
                    decoded.len(),
                )
            };
            assert!(dec >= 0, "decode failed: {dec}");
            assert_eq!(&decoded[..dec as usize], payload.as_slice());
        }

        let h = ((rng.next() % 8) as usize).max(1);
        let w = ((rng.next() % 8) as usize).max(1);
        let tile = ((rng.next() % 4) as usize).max(1);
        let prev = vec![(rng.next() & 0xff) as u8; h * w * 3];
        let curr = vec![(rng.next() & 0xff) as u8; h * w * 3];
        let mut coords = vec![0u16; 64 * 2];
        let mut rms = vec![0.0f32; 64];
        // SAFETY: properly aligned slices matching h*w*3 and 64 tile outputs.
        let dt = unsafe {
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
        assert!(dt >= 0, "delta tile failed: {dt}");

        let m = ((rng.next() % 4) as usize).max(1);
        let k = ((rng.next() % 8) as usize).max(1);
        let n = ((rng.next() % 4) as usize).max(1);
        let x = vec![0.25f32; m * k];
        let w_packed = vec![0x55u8; n * k.div_ceil(4)];
        let mut out = vec![0.0f32; m * n];
        // SAFETY: properly aligned slices matching m, k, n and row-padded ternary weights.
        let rc = unsafe {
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
        assert_eq!(rc, 0, "ternary matmul failed: {rc}");
    }
}
