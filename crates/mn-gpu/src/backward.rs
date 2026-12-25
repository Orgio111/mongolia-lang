#![forbid(unsafe_code)]
//! Exact forward/backward kernels for GPU-resident Transformer training:
//! 1. `matmul_backward` (`dA`, `dB`, optional `dbias`)
//! 2. `rmsnorm_backward` (`dx`, `dgamma`)
//! 3. `rope_backward` (`dq`, `dk` with long-context scaling)
//! 4. `flash_causal_attention_forward` + `flash_causal_attention_backward` (`dQ`, `dK`, `dV`)
//! 5. `swiglu_backward` (`d_gate`, `d_up`)
//! 6. `fused_cross_entropy_forward_backward` (stable LSE loss + `d_logits`)

use crate::GpuError;

/// `C = A(m,k) * B(k,n)` backward given `dC(m,n)` -> `(dA, dB, dbias)`.
#[allow(clippy::type_complexity)]
pub fn matmul_backward(
    a: &[f32],
    b: &[f32],
    dc: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), GpuError> {
    if a.len() != m * k || b.len() != k * n || dc.len() != m * n {
        return Err(GpuError::ShapeMismatch(
            "matmul_backward shape mismatch".into(),
        ));
    }
    let mut da = vec![0.0f32; m * k];
    let mut db = vec![0.0f32; k * n];
    let mut dbias = vec![0.0f32; n];
    for i in 0..m {
        for j in 0..n {
            let g = dc[i * n + j];
            dbias[j] += g;
            for p in 0..k {
                da[i * k + p] += g * b[p * n + j];
                db[p * n + j] += a[i * k + p] * g;
            }
        }
    }
    Ok((da, db, dbias))
}

/// Forward RMSNorm for a `[rows, dim]` matrix.
pub fn rmsnorm_forward(
    x: &[f32],
    gamma: &[f32],
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<Vec<f32>, GpuError> {
    if x.len() != rows * dim || gamma.len() != dim {
        return Err(GpuError::ShapeMismatch(
            "rmsnorm_forward shape mismatch".into(),
        ));
    }
    let mut y = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let ss: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let inv = (1.0 / (ss / dim as f64 + f64::from(eps)).sqrt()) as f32;
        for c in 0..dim {
            y[r * dim + c] = row[c] * inv * gamma[c];
        }
    }
    Ok(y)
}

/// Backward RMSNorm for `[rows, dim]` returning `(dx, dgamma)`.
pub fn rmsnorm_backward(
    x: &[f32],
    gamma: &[f32],
    dy: &[f32],
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
    if x.len() != rows * dim || dy.len() != rows * dim || gamma.len() != dim {
        return Err(GpuError::ShapeMismatch(
            "rmsnorm_backward shape mismatch".into(),
        ));
    }
    let mut dx = vec![0.0f32; rows * dim];
    let mut dgamma = vec![0.0f32; dim];
    let d_f = dim as f64;
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let grow = &dy[r * dim..(r + 1) * dim];
        let ss: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let inv = 1.0 / (ss / d_f + f64::from(eps)).sqrt();
        let inv3 = inv * inv * inv;
        let mut dot_xg = 0.0f64;
        for c in 0..dim {
            let xhat = f64::from(row[c]) * inv;
            dgamma[c] += (f64::from(grow[c]) * xhat) as f32;
            dot_xg += f64::from(grow[c]) * f64::from(gamma[c]) * f64::from(row[c]);
        }
        let coeff = dot_xg * inv3 / d_f;
        for c in 0..dim {
            dx[r * dim + c] =
                (f64::from(grow[c]) * f64::from(gamma[c]) * inv - f64::from(row[c]) * coeff) as f32;
        }
    }
    Ok((dx, dgamma))
}

/// Apply Rotary Positional Embeddings (RoPE) with `context_scale >= 1.0`.
/// Shape: `[seq, heads * head_dim]`, `head_dim` must be even.
#[allow(clippy::too_many_arguments)]
pub fn rope_apply(
    x: &[f32],
    seq: usize,
    heads: usize,
    head_dim: usize,
    pos_offset: usize,
    base_theta: f32,
    context_scale: f32,
    inverse: bool,
) -> Result<Vec<f32>, GpuError> {
    if !head_dim.is_multiple_of(2) || x.len() != seq * heads * head_dim {
        return Err(GpuError::ShapeMismatch("rope_apply invalid shape".into()));
    }
    let scale = context_scale.max(1.0) as f64;
    let theta = f64::from(base_theta);
    let mut out = vec![0.0f32; x.len()];
    let row_stride = heads * head_dim;
    for t in 0..seq {
        let pos = (t + pos_offset) as f64 / scale;
        for h in 0..heads {
            let base = t * row_stride + h * head_dim;
            for i in 0..(head_dim / 2) {
                let freq = pos / theta.powf((2 * i) as f64 / head_dim as f64);
                let (mut s, c) = freq.sin_cos();
                if inverse {
                    s = -s;
                }
                let x0 = f64::from(x[base + 2 * i]);
                let x1 = f64::from(x[base + 2 * i + 1]);
                out[base + 2 * i] = (x0 * c - x1 * s) as f32;
                out[base + 2 * i + 1] = (x0 * s + x1 * c) as f32;
            }
        }
    }
    Ok(out)
}

/// RoPE backward is the exact transpose (inverse rotation `-theta`).
#[allow(clippy::too_many_arguments)]
pub fn rope_backward(
    dq_out: &[f32],
    dk_out: &[f32],
    seq: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    base_theta: f32,
    context_scale: f32,
) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
    let dq = rope_apply(
        dq_out,
        seq,
        q_heads,
        head_dim,
        pos_offset,
        base_theta,
        context_scale,
        true,
    )?;
    let dk = rope_apply(
        dk_out,
        seq,
        kv_heads,
        head_dim,
        pos_offset,
        base_theta,
        context_scale,
        true,
    )?;
    Ok((dq, dk))
}

/// FlashAttention-style tiled causal online-softmax forward returning `(O, LSE)`.
/// Supports GQA (`n_heads % n_kv_heads == 0`).
pub fn flash_causal_attention_forward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
    if n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
        return Err(GpuError::ShapeMismatch("invalid GQA head counts".into()));
    }
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    if q.len() != seq * q_dim || k.len() != seq * kv_dim || v.len() != seq * kv_dim {
        return Err(GpuError::ShapeMismatch(
            "flash attention shape mismatch".into(),
        ));
    }
    let scale = 1.0 / (head_dim as f64).sqrt();
    let group_size = n_heads / n_kv_heads;
    let mut out = vec![0.0f32; seq * q_dim];
    let mut lse = vec![0.0f32; seq * n_heads];

    for t in 0..seq {
        for h in 0..n_heads {
            let kvh = h / group_size;
            let q_off = t * q_dim + h * head_dim;
            let mut m = f64::NEG_INFINITY;
            let mut l = 0.0f64;
            let mut acc = vec![0.0f64; head_dim];
            for s in 0..=t {
                let k_off = s * kv_dim + kvh * head_dim;
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += f64::from(q[q_off + d]) * f64::from(k[k_off + d]);
                }
                let score = dot * scale;
                let m_new = m.max(score);
                let alpha = (m - m_new).exp();
                let beta = (score - m_new).exp();
                l = l * alpha + beta;
                for d in 0..head_dim {
                    acc[d] = acc[d] * alpha + beta * f64::from(v[k_off + d]);
                }
                m = m_new;
            }
            for d in 0..head_dim {
                out[q_off + d] = (acc[d] / l) as f32;
            }
            lse[t * n_heads + h] = (m + l.ln()) as f32;
        }
    }
    Ok((out, lse))
}

/// FlashAttention-style causal attention backward using saved `O` and `LSE` ($O(N)$ saved memory).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn flash_causal_attention_backward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    o: &[f32],
    lse: &[f32],
    dout: &[f32],
    seq: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), GpuError> {
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    if q.len() != seq * q_dim
        || o.len() != seq * q_dim
        || dout.len() != seq * q_dim
        || lse.len() != seq * n_heads
    {
        return Err(GpuError::ShapeMismatch(
            "flash attention backward shape mismatch".into(),
        ));
    }
    let scale = 1.0 / (head_dim as f64).sqrt();
    let group_size = n_heads / n_kv_heads;
    let mut dq = vec![0.0f32; seq * q_dim];
    let mut dk = vec![0.0f32; seq * kv_dim];
    let mut dv = vec![0.0f32; seq * kv_dim];

    for t in 0..seq {
        for h in 0..n_heads {
            let kvh = h / group_size;
            let q_off = t * q_dim + h * head_dim;
            let l_th = f64::from(lse[t * n_heads + h]);
            let mut delta = 0.0f64;
            for d in 0..head_dim {
                delta += f64::from(dout[q_off + d]) * f64::from(o[q_off + d]);
            }
            for s in 0..=t {
                let k_off = s * kv_dim + kvh * head_dim;
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += f64::from(q[q_off + d]) * f64::from(k[k_off + d]);
                }
                let p = (dot * scale - l_th).exp();
                let mut dp = 0.0f64;
                for d in 0..head_dim {
                    dp += f64::from(dout[q_off + d]) * f64::from(v[k_off + d]);
                    dv[k_off + d] += (p * f64::from(dout[q_off + d])) as f32;
                }
                let ds = p * (dp - delta) * scale;
                for d in 0..head_dim {
                    dq[q_off + d] += (ds * f64::from(k[k_off + d])) as f32;
                    dk[k_off + d] += (ds * f64::from(q[q_off + d])) as f32;
                }
            }
        }
    }
    Ok((dq, dk, dv))
}

/// Forward SwiGLU: `silu(gate) * up`.
pub fn swiglu_forward(gate: &[f32], up: &[f32]) -> Result<Vec<f32>, GpuError> {
    if gate.len() != up.len() {
        return Err(GpuError::ShapeMismatch(
            "swiglu_forward length mismatch".into(),
        ));
    }
    Ok(gate
        .iter()
        .zip(up)
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect())
}

/// Backward SwiGLU returning `(d_gate, d_up)`.
pub fn swiglu_backward(
    gate: &[f32],
    up: &[f32],
    dout: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
    if gate.len() != up.len() || gate.len() != dout.len() {
        return Err(GpuError::ShapeMismatch(
            "swiglu_backward length mismatch".into(),
        ));
    }
    let mut dg = vec![0.0f32; gate.len()];
    let mut du = vec![0.0f32; up.len()];
    for i in 0..gate.len() {
        let g = f64::from(gate[i]);
        let u = f64::from(up[i]);
        let dy = f64::from(dout[i]);
        let sig = 1.0 / (1.0 + (-g).exp());
        let silu = g * sig;
        let dsilu = sig * (1.0 + g * (1.0 - sig));
        dg[i] = (dy * u * dsilu) as f32;
        du[i] = (dy * silu) as f32;
    }
    Ok((dg, du))
}

/// Fused stable log-sum-exp Cross-Entropy loss + exact gradient `d_logits`.
pub fn fused_cross_entropy_forward_backward(
    logits: &[f32],
    targets: &[usize],
    vocab: usize,
) -> Result<(f32, Vec<f32>), GpuError> {
    let steps = targets.len();
    if steps == 0 || vocab == 0 || logits.len() != steps * vocab {
        return Err(GpuError::ShapeMismatch(
            "cross entropy shape mismatch".into(),
        ));
    }
    let mut dlogits = vec![0.0f32; logits.len()];
    let mut loss_sum = 0.0f64;
    let inv_n = 1.0 / steps as f64;
    for (t, &tgt) in targets.iter().enumerate() {
        if tgt >= vocab {
            return Err(GpuError::ShapeMismatch("target out of vocab range".into()));
        }
        let row = &logits[t * vocab..(t + 1) * vocab];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut sum = 0.0f64;
        for &v in row {
            sum += (f64::from(v) - mx).exp();
        }
        let lse = mx + sum.ln();
        loss_sum += lse - f64::from(row[tgt]);
        for j in 0..vocab {
            let p = (f64::from(row[j]) - lse).exp();
            let y = if j == tgt { 1.0 } else { 0.0 };
            dlogits[t * vocab + j] = ((p - y) * inv_n) as f32;
        }
    }
    Ok(((loss_sum * inv_n) as f32, dlogits))
}
