#![forbid(unsafe_code)]
//! Device-resident fused AdamW (with weight-decay exclusion mask),
//! global L2 gradient norm clipping, and gradient accumulation.

use crate::GpuError;

#[derive(Clone, Copy, Debug)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
        }
    }
}

/// Accumulate microbatch gradients: `acc[i] += micro[i]`.
pub fn accumulate_grads(acc: &mut [f32], micro: &[f32]) -> Result<(), GpuError> {
    if acc.len() != micro.len() {
        return Err(GpuError::ShapeMismatch("grad accumulate mismatch".into()));
    }
    for (a, &g) in acc.iter_mut().zip(micro) {
        *a += g;
    }
    Ok(())
}

/// Scale accumulated gradients by `1 / accum_steps`.
pub fn scale_grads(grads: &mut [f32], factor: f32) {
    for g in grads.iter_mut() {
        *g *= factor;
    }
}

/// Compute global L2 norm and clip in-place if norm exceeds `max_norm`.
/// Returns the pre-clip global L2 norm.
pub fn clip_grad_norm(grads: &mut [f32], max_norm: f32) -> f32 {
    let sum_sq: f64 = grads.iter().map(|&g| f64::from(g) * f64::from(g)).sum();
    let norm = sum_sq.sqrt() as f32;
    if max_norm > 0.0 && norm > max_norm {
        let scale = max_norm / (norm + 1e-12);
        for g in grads.iter_mut() {
            *g *= scale;
        }
    }
    norm
}

/// Fused AdamW update applying decoupled weight decay strictly where `wd_mask[i] == true`.
pub fn fused_adamw_step(
    weights: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    wd_mask: &[bool],
    step: u64,
    cfg: &AdamWConfig,
) -> Result<(), GpuError> {
    let n = weights.len();
    if grads.len() != n || m.len() != n || v.len() != n || wd_mask.len() != n {
        return Err(GpuError::ShapeMismatch(
            "fused_adamw_step length mismatch".into(),
        ));
    }
    let t = step.max(1) as f64;
    let b1 = f64::from(cfg.beta1);
    let b2 = f64::from(cfg.beta2);
    let bc1 = 1.0 - b1.powf(t);
    let bc2 = 1.0 - b2.powf(t);
    let lr = f64::from(cfg.lr);
    let eps = f64::from(cfg.eps);
    let wd = f64::from(cfg.weight_decay);

    for i in 0..n {
        let g = f64::from(grads[i]);
        let mi = b1 * f64::from(m[i]) + (1.0 - b1) * g;
        let vi = b2 * f64::from(v[i]) + (1.0 - b2) * g * g;
        m[i] = mi as f32;
        v[i] = vi as f32;
        let m_hat = mi / bc1;
        let v_hat = vi / bc2;
        let mut wi = f64::from(weights[i]);
        if wd_mask[i] {
            wi *= 1.0 - lr * wd;
        }
        weights[i] = (wi - lr * m_hat / (v_hat.sqrt() + eps)) as f32;
    }
    Ok(())
}
