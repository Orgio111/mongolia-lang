//! Mandatory 8-test FFI & unsafe memory safety regression suite (B01 / VXN-107 / VXN-092).

use omni_rust_core::ffi::{
    omni_delta_tile_diff, omni_ffi_test_panic_boundary, omni_syncslot_decode, omni_syncslot_encode,
    omni_syncslot_encode_fixed, omni_ternary_matmul_f32, omni_ternary_matmul_f32_checked,
};
use omni_rust_core::syncslot::{encode_syncslot_avx2, encode_syncslot_scalar, SLOT_SIZE};
use omni_rust_core::ternary::{pack_2bit, ternary_matmul_f32, ternary_matmul_scalar};
use std::ptr;

#[test]
fn test_ffi_null_pointer() {
    unsafe {
        assert_eq!(omni_syncslot_encode(ptr::null(), 4, ptr::null_mut(), 0, 1), -1);
        assert_eq!(omni_syncslot_encode_fixed(ptr::null(), 4, ptr::null_mut(), 0), -1);
        assert_eq!(omni_syncslot_encode(b"abcd".as_ptr(), 4, ptr::null_mut(), 2, 1), -1);
        assert_eq!(omni_syncslot_decode(ptr::null(), 2, ptr::null_mut(), 0), -1);
        let dummy_slot = [0u16; SLOT_SIZE];
        assert_eq!(omni_syncslot_decode(dummy_slot.as_ptr(), 1, ptr::null_mut(), 4), -1);
        assert_eq!(
            omni_delta_tile_diff(ptr::null(), ptr::null(), 4, 4, 1, 4, 1.0, ptr::null_mut(), ptr::null_mut(), 0),
            -1
        );
        let frame = [0u8; 16];
        assert_eq!(
            omni_delta_tile_diff(frame.as_ptr(), frame.as_ptr(), 4, 4, 1, 4, 1.0, ptr::null_mut(), ptr::null_mut(), 1),
            -1
        );
        let x = [1.0f32; 4];
        let w = [0u8; 1];
        let mut out = [0.0f32; 4];
        assert_eq!(omni_ternary_matmul_f32(ptr::null(), w.as_ptr(), 1.0, 2, 2, 2, out.as_mut_ptr()), -1);
        assert_eq!(omni_ternary_matmul_f32(x.as_ptr(), ptr::null(), 1.0, 2, 2, 2, out.as_mut_ptr()), -1);
        assert_eq!(omni_ternary_matmul_f32(x.as_ptr(), w.as_ptr(), 1.0, 2, 2, 2, ptr::null_mut()), -1);
    }
}

#[test]
fn test_ffi_zero_length() {
    unsafe {
        assert_eq!(omni_syncslot_encode(ptr::null(), 0, ptr::null_mut(), 0, 1), 0);
        assert_eq!(omni_syncslot_encode_fixed(ptr::null(), 0, ptr::null_mut(), 0), 0);
        assert_eq!(omni_syncslot_decode(ptr::null(), 0, ptr::null_mut(), 0), 0);
        let f = [0u8; 4];
        assert_eq!(
            omni_delta_tile_diff(f.as_ptr(), f.as_ptr(), 0, 2, 2, 2, 0.0, ptr::null_mut(), ptr::null_mut(), 0),
            -2
        );
        let x = [1.0f32; 1];
        let w = [0u8; 1];
        let mut out = [0.0f32; 1];
        assert_eq!(omni_ternary_matmul_f32_checked(x.as_ptr(), w.as_ptr(), 1.0, 0, 1, 1, out.as_mut_ptr(), 1), -2);
        assert_eq!(omni_ternary_matmul_f32_checked(x.as_ptr(), w.as_ptr(), 1.0, 1, 0, 1, out.as_mut_ptr(), 1), -2);
        assert_eq!(omni_ternary_matmul_f32_checked(x.as_ptr(), w.as_ptr(), 1.0, 1, 1, 0, out.as_mut_ptr(), 1), -2);
    }
}

#[test]
fn test_ffi_overflow() {
    unsafe {
        let b = [1u8; 8];
        assert_eq!(omni_syncslot_encode(b.as_ptr(), usize::MAX, ptr::null_mut(), 0, 1), -2);
        let s = [0u16; SLOT_SIZE];
        assert_eq!(omni_syncslot_decode(s.as_ptr(), usize::MAX, ptr::null_mut(), 0), -2);
        assert_eq!(
            omni_delta_tile_diff(b.as_ptr(), b.as_ptr(), usize::MAX, 4, 3, 16, 1.0, ptr::null_mut(), ptr::null_mut(), 0),
            -2
        );
        assert_eq!(
            omni_delta_tile_diff(b.as_ptr(), b.as_ptr(), 2, 2, 2, 2, f32::NAN, ptr::null_mut(), ptr::null_mut(), 0),
            -2
        );
        assert_eq!(
            omni_delta_tile_diff(b.as_ptr(), b.as_ptr(), 2, 2, 2, 2, -1.0, ptr::null_mut(), ptr::null_mut(), 0),
            -2
        );
        let x = [1.0f32; 4];
        let mut out = [0.0f32; 4];
        assert_eq!(omni_ternary_matmul_f32_checked(x.as_ptr(), b.as_ptr(), 1.0, usize::MAX, 2, 2, out.as_mut_ptr(), 4), -2);
        assert_eq!(omni_ternary_matmul_f32_checked(x.as_ptr(), b.as_ptr(), f32::NAN, 2, 2, 2, out.as_mut_ptr(), 4), -2);
        assert_eq!(omni_ternary_matmul_f32_checked(x.as_ptr(), b.as_ptr(), f32::INFINITY, 2, 2, 2, out.as_mut_ptr(), 4), -2);
    }
}

#[test]
fn test_ffi_unaligned() {
    unsafe {
        let mut raw = [0u8; 128];
        let unaligned_u16_mut = raw.as_mut_ptr().add(1) as *mut u16;
        let data = b"hello world";
        assert_eq!(omni_syncslot_encode(data.as_ptr(), data.len(), unaligned_u16_mut, 4, 0), -4);
        assert_eq!(omni_syncslot_encode_fixed(data.as_ptr(), data.len(), unaligned_u16_mut, 4), -4);
        assert_eq!(omni_syncslot_decode(unaligned_u16_mut, 1, raw.as_mut_ptr(), 12), -4);
        let unaligned_f32 = raw.as_mut_ptr().add(1) as *mut f32;
        let w = [0u8; 4];
        let x = [1.0f32; 4];
        assert_eq!(omni_ternary_matmul_f32_checked(unaligned_f32, w.as_ptr(), 1.0, 2, 2, 2, x.as_ptr() as *mut f32, 4), -4);
        assert_eq!(omni_ternary_matmul_f32_checked(x.as_ptr(), w.as_ptr(), 1.0, 2, 2, 2, unaligned_f32, 4), -4);
    }
}

#[test]
fn test_ffi_output_capacity() {
    unsafe {
        let data = b"The quick brown fox jumps over the lazy dog 1234567890!";
        let req = omni_syncslot_encode(data.as_ptr(), data.len(), ptr::null_mut(), 0, 1);
        assert!(req > 1);
        let mut small = vec![0u16; SLOT_SIZE]; // capacity = 1 slot
        let rc = omni_syncslot_encode(data.as_ptr(), data.len(), small.as_mut_ptr(), 1, 1);
        assert_eq!(rc, -req);

        let mut ok_buf = vec![0u16; (req as usize) * SLOT_SIZE];
        let written = omni_syncslot_encode(data.as_ptr(), data.len(), ok_buf.as_mut_ptr(), req as usize, 1);
        assert_eq!(written, req);

        let mut tiny_out = vec![0u8; 2];
        let dec_rc = omni_syncslot_decode(ok_buf.as_ptr(), req as usize, tiny_out.as_mut_ptr(), tiny_out.len());
        assert_eq!(dec_rc, -(data.len() as isize));

        let x = [1.0f32; 6];
        let w = pack_2bit(&[1, -1, 0, 1, 0, 1]);
        let mut out = [0.0f32; 1];
        assert_eq!(omni_ternary_matmul_f32_checked(x.as_ptr(), w.as_ptr(), 1.0, 2, 3, 2, out.as_mut_ptr(), 1), -2);
    }
}

#[test]
fn test_ffi_aliasing_contract() {
    unsafe {
        let mut shared = vec![0u16; 64];
        let in_ptr = shared.as_ptr() as *const u8;
        let out_ptr = shared.as_mut_ptr();
        assert_eq!(omni_syncslot_encode(in_ptr, 16, out_ptr, 4, 0), -5);
        assert_eq!(omni_syncslot_encode_fixed(in_ptr, 16, out_ptr, 4), -5);
        assert_eq!(omni_syncslot_decode(shared.as_ptr(), 2, shared.as_mut_ptr() as *mut u8, 24), -5);

        let mut mats = [1.0f32; 16];
        let w = [0u8; 4];
        assert_eq!(
            omni_ternary_matmul_f32_checked(mats.as_ptr(), w.as_ptr(), 1.0, 2, 4, 2, mats.as_mut_ptr(), 4),
            -5
        );

        let prev = [0u8; 16];
        let curr = [255u8; 16];
        let mut out_overlap = [0u32; 8];
        assert_eq!(
            omni_delta_tile_diff(
                prev.as_ptr(),
                curr.as_ptr(),
                4,
                4,
                1,
                4,
                1.0,
                out_overlap.as_mut_ptr() as *mut u16,
                out_overlap.as_mut_ptr() as *mut f32,
                2
            ),
            -5
        );
    }
}

#[test]
fn test_scalar_avx2_equivalence() {
    let text = "Сайн байна уу! Mongolia-lang AVX2 vs scalar parity 1234567890 abcdefghijklmnop!".as_bytes();
    assert_eq!(encode_syncslot_scalar(text), encode_syncslot_avx2(text));

    let (m, k, n) = (7usize, 53usize, 13usize);
    let x: Vec<f32> = (0..m * k).map(|i| ((i % 19) as f32 - 9.0) * 0.25).collect();
    let mut w = Vec::new();
    for c in 0..n {
        let row: Vec<i8> = (0..k).map(|j| (((c * 17 + j * 11) % 3) as i8) - 1).collect();
        w.extend(pack_2bit(&row));
    }
    let mut out_s = vec![0.0f32; m * n];
    let mut out_a = vec![0.0f32; m * n];
    ternary_matmul_scalar(&x, &w, 0.5, m, k, n, &mut out_s).unwrap();
    ternary_matmul_f32(&x, &w, 0.5, m, k, n, &mut out_a).unwrap();
    for (a, b) in out_s.iter().zip(&out_a) {
        assert!((a - b).abs() < 1e-5, "scalar={a} avx2={b}");
    }
}

#[test]
fn test_c_abi_panic_boundary() {
    assert_eq!(omni_ffi_test_panic_boundary(0), 0);
    assert_eq!(omni_ffi_test_panic_boundary(1), -3);
}
