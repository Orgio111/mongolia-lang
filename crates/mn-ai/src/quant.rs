#![forbid(unsafe_code)]
//! Post-Training Quantization (PTQ) & calibration metrics:
//! Symmetric & affine block INT8, INT4/NF4, and BitNet 1.58 with MSE/SQNR reporting.

#[derive(Clone, Debug, PartialEq)]
pub struct QuantMetrics {
    pub mse: f64,
    pub max_abs_err: f64,
    pub sqnr_db: f64,
    pub compression_ratio: f64,
}

#[derive(Clone, Debug)]
pub struct AffineInt8 {
    pub codes: Vec<i8>,
    pub scales: Vec<f32>,
    pub zero_points: Vec<i8>,
    pub block_size: usize,
}

pub fn quant_metrics(
    orig: &[f32],
    deq: &[f32],
    orig_bytes: usize,
    quant_bytes: usize,
) -> QuantMetrics {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&o, &d) in orig.iter().zip(deq) {
        let diff = f64::from(o) - f64::from(d);
        sig += f64::from(o) * f64::from(o);
        err += diff * diff;
        max_abs = max_abs.max(diff.abs());
    }
    let mse = err / orig.len().max(1) as f64;
    let sqnr_db = if err > 0.0 {
        10.0 * (sig / err).log10()
    } else {
        120.0
    };
    QuantMetrics {
        mse,
        max_abs_err: max_abs,
        sqnr_db,
        compression_ratio: orig_bytes as f64 / quant_bytes.max(1) as f64,
    }
}

pub fn quantize_affine_i8(x: &[f32], block_size: usize) -> AffineInt8 {
    let bs = block_size.max(1);
    let mut codes = Vec::with_capacity(x.len());
    let mut scales = Vec::with_capacity(x.len().div_ceil(bs));
    let mut zero_points = Vec::with_capacity(x.len().div_ceil(bs));
    for chunk in x.chunks(bs) {
        let mn = chunk.iter().copied().fold(f32::INFINITY, f32::min);
        let mx = chunk.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let scale = ((mx - mn) / 254.0).max(1e-8);
        let zp = ((-127.0 - mn / scale).round().clamp(-127.0, 127.0)) as i8;
        scales.push(scale);
        zero_points.push(zp);
        for &v in chunk {
            let q = (v / scale + f32::from(zp)).round().clamp(-127.0, 127.0) as i8;
            codes.push(q);
        }
    }
    AffineInt8 {
        codes,
        scales,
        zero_points,
        block_size: bs,
    }
}

pub fn dequantize_affine_i8(q: &AffineInt8) -> Vec<f32> {
    let mut out = Vec::with_capacity(q.codes.len());
    for (bi, chunk) in q.codes.chunks(q.block_size).enumerate() {
        let s = q.scales[bi];
        let zp = f32::from(q.zero_points[bi]);
        for &c in chunk {
            out.push((f32::from(c) - zp) * s);
        }
    }
    out
}

/// Calibrate activation clipping threshold at the given percentile (e.g. `0.99`).
pub fn calibrate_absmax_percentile(samples: &[f32], percentile: f32) -> f32 {
    if samples.is_empty() {
        return 1.0;
    }
    let mut abs: Vec<f32> = samples.iter().map(|v| v.abs()).collect();
    abs.sort_by(|a, b| a.total_cmp(b));
    let idx = ((abs.len() - 1) as f32 * percentile.clamp(0.0, 1.0)).round() as usize;
    abs[idx.min(abs.len() - 1)].max(1e-8)
}
