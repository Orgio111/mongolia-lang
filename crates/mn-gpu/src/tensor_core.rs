#![forbid(unsafe_code)]
//! Tiled mixed-precision Tensor Core GEMM (`BF16`, `FP16`, `TF32` -> `FP32` accumulate)
//! with fused epilogues (`None`, `Bias`, `BiasSilu`, `BiasGelu`, `BiasResidual`).

use crate::GpuError;
use mn_core::hardware::detect;
use mn_core::simd::{gemm_f32_simd, round_fp16};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TcPrecision {
    Bf16,
    Fp16,
    Tf32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Epilogue {
    None,
    Bias,
    BiasSilu,
    BiasGelu,
    BiasResidual,
}

/// Round finite `f32` to bfloat16 (round-to-nearest-even) and back to `f32`.
#[inline]
pub fn round_bf16(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let bits = x.to_bits();
    let round_bias = 0x7FFF_u32 + ((bits >> 16) & 1);
    f32::from_bits(bits.wrapping_add(round_bias) & 0xFFFF_0000)
}

/// Round finite `f32` to TensorFloat-32 (8 exponent bits, 10 mantissa bits, round-to-nearest).
#[inline]
pub fn round_tf32(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let bits = x.to_bits();
    let rounded = (bits.wrapping_add(0x0000_1000)) & 0xFFFF_E000;
    f32::from_bits(rounded)
}

#[inline]
pub fn round_tc_precision(x: f32, p: TcPrecision) -> f32 {
    match p {
        TcPrecision::Bf16 => round_bf16(x),
        TcPrecision::Fp16 => round_fp16(x),
        TcPrecision::Tf32 => round_tf32(x),
    }
}

/// Execute `C = epilogue(A_q(m,k) * B_q(k,n))` with `FP32` accumulation and fused epilogue.
#[allow(clippy::too_many_arguments)]
pub fn gemm_tensor_core(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    precision: TcPrecision,
    epilogue: Epilogue,
    bias: Option<&[f32]>,
    residual: Option<&[f32]>,
) -> Result<Vec<f32>, GpuError> {
    if a.len() != m * k || b.len() != k * n {
        return Err(GpuError::ShapeMismatch(format!(
            "gemm_tensor_core mismatch: A={} B={} for ({m},{k})x({k},{n})",
            a.len(),
            b.len()
        )));
    }
    if matches!(
        epilogue,
        Epilogue::Bias | Epilogue::BiasSilu | Epilogue::BiasGelu | Epilogue::BiasResidual
    ) && bias.is_some_and(|bs| bs.len() != n)
    {
        return Err(GpuError::ShapeMismatch("bias length != N".into()));
    }
    if epilogue == Epilogue::BiasResidual && residual.is_some_and(|r| r.len() != m * n) {
        return Err(GpuError::ShapeMismatch("residual length != M*N".into()));
    }

    let aq: Vec<f32> = a
        .iter()
        .map(|&v| round_tc_precision(v, precision))
        .collect();
    let bq: Vec<f32> = b
        .iter()
        .map(|&v| round_tc_precision(v, precision))
        .collect();
    let feats = detect(Duration::from_secs(1)).features;
    let mut c = gemm_f32_simd(&aq, &bq, m, k, n, &feats)
        .map_err(|e| GpuError::ShapeMismatch(e.to_string()))?;

    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    if epilogue != Epilogue::None {
        for r in 0..m {
            for col in 0..n {
                let idx = r * n + col;
                let mut v = c[idx] + bias.map_or(0.0, |bs| bs[col]);
                v = match epilogue {
                    Epilogue::None | Epilogue::Bias => v,
                    Epilogue::BiasSilu => v / (1.0 + (-v).exp()),
                    Epilogue::BiasGelu => {
                        0.5 * v * (1.0 + (SQRT_2_OVER_PI * (v + 0.044_715 * v * v * v)).tanh())
                    }
                    Epilogue::BiasResidual => v + residual.map_or(0.0, |res| res[idx]),
                };
                c[idx] = v;
            }
        }
    }
    Ok(c)
}
