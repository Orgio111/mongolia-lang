//! Phase 5 E01: CPU SIMD runtime feature detection, scalar/SIMD dispatch parity,
//! odd tail lengths, error/overflow rejections, and multi-threaded safety tests.

use mn_core::{
    hardware::{self, CpuFeatures},
    simd,
};
use std::{thread, time::Duration};

fn scalar_features() -> CpuFeatures {
    CpuFeatures::default()
}

fn host_features() -> CpuFeatures {
    hardware::detect(Duration::from_secs(1)).features
}

fn det_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let v = (s % 2001) as i32 - 1000;
            v as f32 * 0.01
        })
        .collect()
}

fn det_f64(n: usize, seed: u64) -> Vec<f64> {
    det_f32(n, seed).into_iter().map(f64::from).collect()
}

fn det_i8(n: usize, seed: u64) -> Vec<i8> {
    let mut s = seed.wrapping_add(0xbf58_476d_1ce4_e5b9);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s % 255) as i32 - 127) as i8
        })
        .collect()
}

#[test]
fn runtime_dispatch_matches_scalar_across_tail_lengths() {
    let sc = scalar_features();
    let hw = host_features();

    for &n in &[0usize, 1, 3, 7, 15, 17, 33, 65] {
        let a = det_f32(n, 1 + n as u64);
        let b = det_f32(n, 100 + n as u64);
        let d_sc = simd::dot(&a, &b, &sc).unwrap();
        let d_hw = simd::dot(&a, &b, &hw).unwrap();
        let tol = 1e-3 * (n.max(1) as f32);
        assert!(
            (d_sc - d_hw).abs() <= tol,
            "dot mismatch n={n}: sc={d_sc} hw={d_hw}"
        );

        let ia = det_i8(n, 200 + n as u64);
        let ib = det_i8(n, 300 + n as u64);
        let di_sc = simd::dot_i8(&ia, &ib, &sc).unwrap();
        let di_hw = simd::dot_i8(&ia, &ib, &hw).unwrap();
        assert_eq!(di_sc, di_hw, "dot_i8 exact parity failed for n={n}");

        let w = det_f32(n, 400 + n as u64);
        let r_sc = simd::rmsnorm_f32(&a, &w, 1e-5, &sc).unwrap();
        let r_hw = simd::rmsnorm_f32(&a, &w, 1e-5, &hw).unwrap();
        assert_eq!(r_sc.len(), r_hw.len());
        for (x, y) in r_sc.iter().zip(&r_hw) {
            assert!((x - y).abs() <= 1e-3, "rmsnorm n={n}: {x} vs {y}");
        }

        let s_sc = simd::softmax_f32(&a, &sc);
        let s_hw = simd::softmax_f32(&a, &hw);
        assert_eq!(s_sc.len(), s_hw.len());
        for (x, y) in s_sc.iter().zip(&s_hw) {
            assert!((x - y).abs() <= 1e-5, "softmax n={n}: {x} vs {y}");
        }
        if n > 0 {
            let sum: f32 = s_hw.iter().sum();
            assert!((sum - 1.0).abs() <= 1e-4, "softmax sum n={n}: {sum}");
        }

        // BF16 & FP16 round-trip dot products are finite and shape-checked.
        let ab = simd::quantize_bf16(&a);
        let bb = simd::quantize_bf16(&b);
        assert!(simd::dot_bf16(&ab, &bb).unwrap().is_finite());

        let ah = simd::quantize_fp16(&a);
        let bh = simd::quantize_fp16(&b);
        assert!(simd::dot_fp16(&ah, &bh).unwrap().is_finite());
    }
}

#[test]
fn matvec_gemm_ternary_nf4_parity_and_errors() {
    let sc = scalar_features();
    let hw = host_features();

    for &(m, k, n) in &[(1, 1, 1), (3, 7, 5), (5, 17, 9)] {
        let a32 = det_f32(m * k, 11);
        let b32 = det_f32(k * n, 22);
        let mv_sc = simd::matvec(&a32, m, k, &b32[..k], &sc).unwrap();
        let mv_hw = simd::matvec(&a32, m, k, &b32[..k], &hw).unwrap();
        for (x, y) in mv_sc.iter().zip(&mv_hw) {
            assert!((x - y).abs() <= 1e-3);
        }

        let g32_sc = simd::gemm_f32_scalar(&a32, &b32, m, k, n).unwrap();
        let g32_hw = simd::gemm_f32(&a32, &b32, m, k, n, &hw).unwrap();
        for (x, y) in g32_sc.iter().zip(&g32_hw) {
            assert!((x - y).abs() <= 1e-3);
        }

        let a64 = det_f64(m * k, 33);
        let b64 = det_f64(k * n, 44);
        let g64_sc = simd::gemm_f64_scalar(&a64, &b64, m, k, n).unwrap();
        let g64_hw = simd::gemm_f64(&a64, &b64, m, k, n, &hw).unwrap();
        for (x, y) in g64_sc.iter().zip(&g64_hw) {
            assert!((x - y).abs() <= 1e-9);
        }

        // Ternary BitNet 1.58b parity.
        let codes: Vec<i8> = (0..n * k).map(|i| (i % 3) as i8 - 1).collect();
        let packed_t = simd::pack_ternary(&codes).unwrap();
        let scales_t = vec![0.5f32; n];
        let t_sc = simd::matmul_ternary_f32(&packed_t, &scales_t, &a32, m, n, k, &sc).unwrap();
        let t_hw = simd::matmul_ternary_f32(&packed_t, &scales_t, &a32, m, n, k, &hw).unwrap();
        for (x, y) in t_sc.iter().zip(&t_hw) {
            assert!((x - y).abs() <= 1e-3);
        }

        // NF4 grouped matmul parity.
        let gs = 4usize;
        let groups_per_row = k.div_ceil(gs);
        let packed_nf4 = vec![0x37u8; (n * k).div_ceil(2)];
        let scales_nf4 = vec![0.25f32; n * groups_per_row];
        let n_sc = simd::matmul_nf4_f32(&packed_nf4, &scales_nf4, gs, &a32, m, n, k, &sc).unwrap();
        let n_hw = simd::matmul_nf4_f32(&packed_nf4, &scales_nf4, gs, &a32, m, n, k, &hw).unwrap();
        for (x, y) in n_sc.iter().zip(&n_hw) {
            assert!((x - y).abs() <= 1e-3);
        }
    }

    // Negative cases: length mismatch & overflow.
    assert!(simd::dot(&[1.0, 2.0], &[1.0], &hw).is_err());
    assert!(simd::dot_i8(&[1, 2], &[1], &hw).is_err());
    assert!(simd::dot_bf16(&[1], &[1, 2]).is_err());
    assert!(simd::dot_fp16(&[1], &[1, 2]).is_err());
    assert!(simd::rmsnorm_f32(&[1.0], &[1.0, 2.0], 1e-5, &hw).is_err());
    assert!(simd::gemm_f32(&[], &[], usize::MAX, 2, 1, &hw).is_err());
    assert!(simd::gemm_f64(&[], &[], usize::MAX, 2, 1, &hw).is_err());
    assert!(simd::matvec(&[], usize::MAX, 2, &[1.0, 2.0], &hw).is_err());
    assert!(simd::matmul_ternary_f32(&[], &[], &[], 1, usize::MAX, 2, &hw).is_err());
    assert!(simd::matmul_nf4_f32(&[], &[], 0, &[], 1, 1, 1, &hw).is_err());
}

#[test]
fn simd_dispatch_is_thread_safe() {
    let hw = host_features();
    let handles: Vec<_> = (0..4)
        .map(|tid| {
            let f = hw;
            thread::spawn(move || {
                let a = det_f32(65, 500 + tid);
                let b = det_f32(65, 600 + tid);
                let ia = det_i8(65, 700 + tid);
                let ib = det_i8(65, 800 + tid);
                for _ in 0..50 {
                    assert!(simd::dot(&a, &b, &f).unwrap().is_finite());
                    assert_eq!(
                        simd::dot_i8(&ia, &ib, &f).unwrap(),
                        simd::dot_i8_scalar(&ia, &ib).unwrap()
                    );
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}
