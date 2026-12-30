//! Knowledge distillation v2: temperature-scaled Forward KL and Schulman `k3`
//! non-negative Reverse KL estimator with analytic gradients.

fn log_softmax_temp(logits: &[f32], temp: f32) -> (Vec<f32>, Vec<f32>) {
    let inv_t = 1.0 / temp;
    let max_v = logits
        .iter()
        .map(|&v| v * inv_t)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &v in logits {
        let e = (v * inv_t - max_v).exp();
        probs.push(e);
        sum += e;
    }
    let log_z = max_v + sum.max(1e-30).ln();
    let mut log_probs = Vec::with_capacity(logits.len());
    for (&v, p) in logits.iter().zip(&mut probs) {
        *p /= sum.max(1e-30);
        log_probs.push(v * inv_t - log_z);
    }
    (log_probs, probs)
}

/// Temperature-scaled Forward KL: `T^2 * KL(p_teacher || p_student)` and gradient w.r.t. `student_logits`.
pub fn forward_kl_and_grad(
    student_logits: &[f32],
    teacher_logits: &[f32],
    temp: f32,
) -> Result<(f32, Vec<f32>), String> {
    if student_logits.len() != teacher_logits.len() || student_logits.is_empty() {
        return Err("distill logits shape mismatch".into());
    }
    if !(temp.is_finite() && temp > 0.0) {
        return Err("distill temperature must be finite and > 0".into());
    }
    let (log_ps, ps) = log_softmax_temp(student_logits, temp);
    let (log_pt, pt) = log_softmax_temp(teacher_logits, temp);
    let t2 = temp * temp;
    let kl: f32 = pt
        .iter()
        .zip(&log_pt)
        .zip(&log_ps)
        .map(|((&p, &lpt), &lps)| p * (lpt - lps))
        .sum::<f32>()
        .max(0.0);
    let grad = ps
        .iter()
        .zip(&pt)
        .map(|(&s, &t)| temp * (s - t))
        .collect();
    Ok((t2 * kl, grad))
}

/// Schulman `k3` non-negative Reverse KL estimator: `T^2 * sum_i p_s(i) * (r_i - 1 - ln(r_i))`
/// where `r_i = p_t(i) / p_s(i)`. Guaranteed `>= 0.0`.
pub fn reverse_kl_k3_and_grad(
    student_logits: &[f32],
    teacher_logits: &[f32],
    temp: f32,
) -> Result<(f32, Vec<f32>), String> {
    if student_logits.len() != teacher_logits.len() || student_logits.is_empty() {
        return Err("distill logits shape mismatch".into());
    }
    if !(temp.is_finite() && temp > 0.0) {
        return Err("distill temperature must be finite and > 0".into());
    }
    let (log_ps, ps) = log_softmax_temp(student_logits, temp);
    let (log_pt, _pt) = log_softmax_temp(teacher_logits, temp);
    let mut k3 = 0.0f32;
    let mut delta = Vec::with_capacity(ps.len());
    let mut mean_delta = 0.0f32;
    for i in 0..ps.len() {
        let log_r = (log_pt[i] - log_ps[i]).clamp(-30.0, 30.0);
        let r = log_r.exp();
        // Per-term Schulman k3 estimator is strictly non-negative (r - 1 - ln r >= 0).
        let term = (r - 1.0 - log_r).max(0.0);
        k3 += ps[i] * term;
        let d = -log_r; // ln(p_s) - ln(p_t)
        delta.push(d);
        mean_delta += ps[i] * d;
    }
    let grad = ps
        .iter()
        .zip(&delta)
        .map(|(&s, &d)| temp * s * (d - mean_delta))
        .collect();
    Ok((temp * temp * k3.max(0.0), grad))
}

/// Hard-target cross-entropy loss and gradient w.r.t. logits.
pub fn cross_entropy_and_grad(logits: &[f32], target: usize) -> (f32, Vec<f32>) {
    let (log_p, p) = log_softmax_temp(logits, 1.0);
    let loss = -log_p[target];
    let mut grad = p;
    grad[target] -= 1.0;
    (loss, grad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k3_is_always_non_negative_and_distilled_student_beats_baseline() {
        let (n_classes, dim) = (6usize, 8usize);
        // True teacher weight matrix (calibrated soft distribution).
        let mut s = 17u64;
        let mut rand_f = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let teacher_w: Vec<f32> = (0..n_classes * dim).map(|_| rand_f() * 1.5).collect();
        let matvec = |w: &[f32], x: &[f32]| -> Vec<f32> {
            (0..n_classes)
                .map(|c| (0..dim).map(|d| w[c * dim + d] * x[d]).sum())
                .collect()
        };

        // Check k3 >= 0 across extreme distributions.
        for (sl, tl) in [
            (vec![0.0, 0.0, 0.0], vec![10.0, -5.0, -5.0]),
            (vec![1000.0, 1001.0, 999.0], vec![-100.0, 0.0, 100.0]),
            (vec![1.0, 2.0, 3.0], vec![1.0, 2.0, 3.0]),
        ] {
            let (k3, g) = reverse_kl_k3_and_grad(&sl, &tl, 2.0).unwrap();
            assert!(k3 >= 0.0 && k3.is_finite(), "k3={k3}");
            assert!(g.iter().all(|v| v.is_finite()));
        }

        // Train two identical students on scarce/noisy hard labels (one with Forward KL + k3 Reverse KL).
        let train_x: Vec<Vec<f32>> = (0..12)
            .map(|_| (0..dim).map(|_| rand_f()).collect())
            .collect();
        let noisy_y: Vec<usize> = (0..12)
            .map(|i| {
                let tl = matvec(&teacher_w, &train_x[i]);
                let best = tl
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                if i % 3 == 0 {
                    (best + 1) % n_classes
                } else {
                    best
                }
            })
            .collect();
        let val_x: Vec<Vec<f32>> = (0..24)
            .map(|_| (0..dim).map(|_| rand_f()).collect())
            .collect();

        let mut w_base = vec![0.0f32; n_classes * dim];
        let mut w_distill = vec![0.0f32; n_classes * dim];
        for _epoch in 0..80 {
            for (x, &y) in train_x.iter().zip(&noisy_y) {
                // Non-distilled hard-CE baseline.
                let l_base = matvec(&w_base, x);
                let (_, g_base) = cross_entropy_and_grad(&l_base, y);
                for c in 0..n_classes {
                    for d in 0..dim {
                        w_base[c * dim + d] -= 0.08 * g_base[c] * x[d];
                    }
                }
                // Distilled student: Forward KL + Schulman k3 Reverse KL + small hard weight.
                let l_stu = matvec(&w_distill, x);
                let l_tea = matvec(&teacher_w, x);
                let (fkl, g_fkl) = forward_kl_and_grad(&l_stu, &l_tea, 2.0).unwrap();
                let (rkl, g_rkl) = reverse_kl_k3_and_grad(&l_stu, &l_tea, 2.0).unwrap();
                assert!(fkl >= 0.0 && rkl >= 0.0);
                let (_, g_ce) = cross_entropy_and_grad(&l_stu, y);
                for c in 0..n_classes {
                    let g = 0.6 * g_fkl[c] + 0.3 * g_rkl[c] + 0.1 * g_ce[c];
                    for d in 0..dim {
                        w_distill[c * dim + d] -= 0.08 * g * x[d];
                    }
                }
            }
        }

        let eval_kl = |w: &[f32]| -> f32 {
            val_x
                .iter()
                .map(|x| {
                    let s_logits = matvec(w, x);
                    let t_logits = matvec(&teacher_w, x);
                    forward_kl_and_grad(&s_logits, &t_logits, 1.0).unwrap().0
                })
                .sum::<f32>()
                / val_x.len() as f32
        };
        let base_kl = eval_kl(&w_base);
        let distill_kl = eval_kl(&w_distill);
        assert!(
            distill_kl < base_kl * 0.5,
            "expected distilled student ({distill_kl:.4}) to beat baseline ({base_kl:.4})"
        );
    }
}
