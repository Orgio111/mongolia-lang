#![forbid(unsafe_code)]
//! BitNet 1.58-bit (`{-1, 0, +1}`) ternary weights:
//! - Both 4-trits/byte (2-bit lane) AND base-3 **5-trits/byte** (1.60 bits/weight!)
//! - Per-tensor/per-block absmean scale `gamma`
//! - Quantization-Aware Training (QAT) Straight-Through Estimator (STE)
//! - AVX2 CPU ternary GEMV dispatch & memory/throughput benchmark vs FP16/BF16

use mn_core::hardware::detect;
use mn_core::simd::{matvec_bf16, matvec_ternary_avx2, quantize_bf16};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq)]
pub struct PackedBitNet5 {
    pub rows: usize,
    pub cols: usize,
    pub packed_5trit: Vec<u8>,
    pub scales: Vec<f32>,
}

/// Pack ternary values in `{-1, 0, +1}` into base-3 5 trits/byte (`1.60` bits/weight).
pub fn pack_5trit(trits: &[i8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(trits.len().div_ceil(5));
    for chunk in trits.chunks(5) {
        let mut byte = 0u8;
        let mut mul = 1u8;
        for &t in chunk {
            if !(-1..=1).contains(&t) {
                return Err(format!("invalid trit {t}, expected -1..=1"));
            }
            byte += ((t + 1) as u8) * mul;
            mul = mul.saturating_mul(3);
        }
        out.push(byte);
    }
    Ok(out)
}

/// Unpack base-3 5 trits/byte back to `{-1, 0, +1}`.
pub fn unpack_5trit(packed: &[u8], count: usize) -> Result<Vec<i8>, String> {
    let need = count.div_ceil(5);
    if packed.len() < need {
        return Err("truncated 5-trit buffer".into());
    }
    let mut out = Vec::with_capacity(count);
    for &b in &packed[..need] {
        let mut v = b;
        for _ in 0..5 {
            if out.len() == count {
                break;
            }
            let digit = (v % 3) as i8;
            out.push(digit - 1);
            v /= 3;
        }
    }
    Ok(out)
}

/// Quantize FP32 row-major matrix `[rows, cols]` to BitNet 1.58-bit 5-trit/byte packed format.
pub fn quantize_bitnet_5trit(
    w: &[f32],
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<PackedBitNet5, String> {
    if w.len() != rows * cols {
        return Err("bitnet shape mismatch".into());
    }
    let row_bytes = cols.div_ceil(5);
    let mut packed_5trit = Vec::with_capacity(rows * row_bytes);
    let mut scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let gamma = (row.iter().map(|v| v.abs()).sum::<f32>() / cols.max(1) as f32).max(eps);
        scales.push(gamma);
        let row_trits: Vec<i8> = row
            .iter()
            .map(|&val| (val / gamma).round().clamp(-1.0, 1.0) as i8)
            .collect();
        packed_5trit.extend_from_slice(&pack_5trit(&row_trits)?);
    }
    Ok(PackedBitNet5 {
        rows,
        cols,
        packed_5trit,
        scales,
    })
}

/// Forward pass for 5-trit/byte BitNet 1.58-bit GEMV (`y = W_q * x`).
pub fn matvec_bitnet_5trit(w: &PackedBitNet5, x: &[f32]) -> Result<Vec<f32>, String> {
    if x.len() != w.cols {
        return Err("bitnet x length mismatch".into());
    }
    let row_bytes = w.cols.div_ceil(5);
    let mut y = vec![0.0f32; w.rows];
    for r in 0..w.rows {
        let rp = &w.packed_5trit[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        let mut c = 0usize;
        for &b in rp {
            let mut v = b;
            for _ in 0..5 {
                if c >= w.cols {
                    break;
                }
                match v % 3 {
                    0 => acc -= x[c],
                    2 => acc += x[c],
                    _ => {}
                }
                v /= 3;
                c += 1;
            }
        }
        y[r] = acc * w.scales[r];
    }
    Ok(y)
}

/// QAT Straight-Through Estimator forward+backward for BitNet 1.58-bit linear layer.
/// Forward uses `RoundClip(W / (gamma + eps), -1, 1) * gamma`.
/// Backward passes `grad_out` straight through where `|W / (gamma + eps)| <= 1`.
pub fn bitnet_ste_step(
    master_w: &mut [f32],
    x: &[f32],
    target_y: &[f32],
    rows: usize,
    cols: usize,
    lr: f32,
    eps: f32,
) -> Result<f32, String> {
    if master_w.len() != rows * cols || x.len() != cols || target_y.len() != rows {
        return Err("bitnet_ste_step shape mismatch".into());
    }
    let mut loss = 0.0f32;
    let mut grad_w = vec![0.0f32; master_w.len()];
    for r in 0..rows {
        let row = &master_w[r * cols..(r + 1) * cols];
        let gamma = row.iter().map(|v| v.abs()).sum::<f32>() / cols as f32 + eps;
        let mut y_r = 0.0f32;
        for c in 0..cols {
            let q = (row[c] / gamma).round().clamp(-1.0, 1.0);
            y_r += q * gamma * x[c];
        }
        let err = y_r - target_y[r];
        loss += err * err;
        let dy = 2.0 * err / rows as f32;
        for c in 0..cols {
            // Clipped STE indicator |w / gamma| <= 1.5 preserves smooth updates around +-1
            let ratio = (row[c] / gamma).abs();
            if ratio <= 1.5 {
                grad_w[r * cols + c] = dy * x[c];
            }
        }
    }
    for (w, g) in master_w.iter_mut().zip(grad_w) {
        *w -= lr * g;
    }
    Ok(loss / rows as f32)
}

#[derive(Clone, Debug)]
pub struct BitNetBenchReport {
    pub rows: usize,
    pub cols: usize,
    pub bf16_bytes: usize,
    pub ternary_4trit_bytes: usize,
    pub ternary_5trit_bytes: usize,
    pub compression_vs_bf16_5trit: f64,
    pub bf16_ms: f64,
    pub ternary_avx2_ms: f64,
}

pub fn benchmark_bitnet_vs_bf16(
    rows: usize,
    cols: usize,
    iters: usize,
) -> Result<BitNetBenchReport, String> {
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 29) % 19) as f32 * 0.1 - 0.9)
        .collect();
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.07).sin()).collect();
    let feats = detect(Duration::from_secs(1)).features;

    let w_bf16 = quantize_bf16(&w);
    let (p4, s4) =
        mn_core::simd::quantize_ternary_packed(&w, rows, cols).map_err(|e| e.to_string())?;
    let p5 = quantize_bitnet_5trit(&w, rows, cols, 1e-6)?;

    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = matvec_bf16(&w_bf16, rows, cols, &x).map_err(|e| e.to_string())?;
    }
    let bf16_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    for _ in 0..iters {
        let _ = matvec_ternary_avx2(&p4, &s4, rows, cols, &x, &feats).map_err(|e| e.to_string())?;
    }
    let ternary_avx2_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let bf16_bytes = w_bf16.len() * 2;
    let t4_bytes = p4.len() + s4.len() * 4;
    let t5_bytes = p5.packed_5trit.len() + p5.scales.len() * 4;
    Ok(BitNetBenchReport {
        rows,
        cols,
        bf16_bytes,
        ternary_4trit_bytes: t4_bytes,
        ternary_5trit_bytes: t5_bytes,
        compression_vs_bf16_5trit: bf16_bytes as f64 / t5_bytes.max(1) as f64,
        bf16_ms,
        ternary_avx2_ms,
    })
}
