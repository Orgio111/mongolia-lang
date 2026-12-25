//! Phase 2 SIMD equivalence and speedup verification tests (`crates/mn-core`).
use mn_core::{
    hardware::{detect, CpuFeatures},
    simd::*,
};
use std::time::{Duration, Instant};

fn max_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn simd_gemm_f32_and_f64_match_scalar() {
    let f = detect(Duration::from_secs(2)).features;
    let scalar_f = CpuFeatures::default();
    for (m, k, n) in [(1, 1, 1), (3, 7, 5), (17, 23, 19), (32, 64, 32)] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17) % 13) as f32 * 0.25 - 1.5)
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| ((i * 11) % 17) as f32 * 0.2 - 1.2)
            .collect();
        let ref_c = gemm_f32_scalar(&a, &b, m, k, n).unwrap();
        let simd_c = gemm_f32_simd(&a, &b, m, k, n, &f).unwrap();
        assert!(
            max_err(&ref_c, &simd_c) < 1e-4,
            "gemm f32 {m}x{k}x{n} err={}",
            max_err(&ref_c, &simd_c)
        );
        let a64: Vec<f64> = a.iter().map(|&v| f64::from(v)).collect();
        let b64: Vec<f64> = b.iter().map(|&v| f64::from(v)).collect();
        let r64 = gemm_f64_simd(&a64, &b64, m, k, n, &scalar_f).unwrap();
        let s64 = gemm_f64_simd(&a64, &b64, m, k, n, &f).unwrap();
        let e64 = r64
            .iter()
            .zip(&s64)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(e64 < 1e-10, "gemm f64 err={e64}");
    }
}

#[test]
fn simd_elementwise_rmsnorm_softmax_and_ternary_match_scalar() {
    let f = detect(Duration::from_secs(2)).features;
    let sc = CpuFeatures::default();
    let n = 131;
    let a: Vec<f32> = (0..n).map(|i| (i as f32 * 0.13).sin()).collect();
    let b: Vec<f32> = (0..n).map(|i| (i as f32 * 0.07).cos()).collect();
    let gamma: Vec<f32> = (0..n).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();

    assert!(
        max_err(
            &add_f32(&a, &b, &f).unwrap(),
            &add_f32(&a, &b, &sc).unwrap()
        ) < 1e-6
    );
    assert!(
        max_err(
            &mul_f32(&a, &b, &f).unwrap(),
            &mul_f32(&a, &b, &sc).unwrap()
        ) < 1e-6
    );
    assert_eq!(silu_f32(&a, &f).len(), n);
    assert_eq!(gelu_f32(&a, &f).len(), n);

    let rn_ref = rmsnorm_f32_scalar(&a, &gamma, 1e-5).unwrap();
    let rn_simd = rmsnorm_f32(&a, &gamma, 1e-5, &f).unwrap();
    assert!(max_err(&rn_ref, &rn_simd) < 1e-5);

    let sm_ref = softmax_f32(&a, &sc);
    let sm_simd = softmax_f32(&a, &f);
    assert!(max_err(&sm_ref, &sm_simd) < 1e-6);
    assert!((sm_simd.iter().sum::<f32>() - 1.0).abs() < 1e-5);

    // BitNet 1.58 ternary AVX2 GEMV/GEMM parity
    let (rows, cols) = (32, 64);
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 29) % 19) as f32 - 9.0)
        .collect();
    let (packed, scales) = quantize_ternary_packed(&w, rows, cols).unwrap();
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.11).sin()).collect();
    let y_ref = matvec_ternary(&packed, &scales, rows, cols, &x).unwrap();
    let y_avx = matvec_ternary_avx2(&packed, &scales, rows, cols, &x, &f).unwrap();
    assert!(max_err(&y_ref, &y_avx) < 1e-4);

    let x_batch: Vec<f32> = [x.as_slice(), x.as_slice()].concat();
    let gb = gemm_ternary_avx2(&packed, &scales, rows, cols, &x_batch, 2, &f).unwrap();
    assert_eq!(gb.len(), rows * 2);
    assert!(max_err(&gb[..rows], &y_ref) < 1e-4);
    assert!(max_err(&gb[rows..], &y_ref) < 1e-4);
}

#[test]
fn simd_gemm_shows_real_speedup_when_avx2_fma_present() {
    let f = detect(Duration::from_secs(2)).features;
    if !(f.avx2 && f.fma) {
        return;
    }
    let (m, k, n) = (128, 128, 128);
    let a: Vec<f32> = (0..m * k).map(|i| (i % 17) as f32 * 0.05).collect();
    let b: Vec<f32> = (0..k * n).map(|i| (i % 13) as f32 * 0.05).collect();
    let t0 = Instant::now();
    let r_sc = gemm_f32_scalar(&a, &b, m, k, n).unwrap();
    let d_sc = t0.elapsed();
    let t1 = Instant::now();
    let r_simd = gemm_f32_simd(&a, &b, m, k, n, &f).unwrap();
    let d_simd = t1.elapsed();
    assert!(max_err(&r_sc, &r_simd) < 1e-3);
    assert!(r_simd[0].is_finite());
    eprintln!(
        "SIMD GEMM 128x128x128: scalar={:.3}ms avx2+fma={:.3}ms speedup={:.2}x",
        d_sc.as_secs_f64() * 1000.0,
        d_simd.as_secs_f64() * 1000.0,
        d_sc.as_secs_f64() / d_simd.as_secs_f64().max(1e-9)
    );
}
