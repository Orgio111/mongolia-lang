#![forbid(unsafe_code)]
//! Knowledge Distillation: temperature-scaled Forward KL divergence combined
//! with ground-truth Cross-Entropy: `L = (1 - alpha) * CE + alpha * T^2 * KL(p_T || p_S)`.

fn softmax_temp(logits: &[f32], temp: f64) -> Vec<f64> {
    let scaled: Vec<f64> = logits.iter().map(|&v| f64::from(v) / temp).collect();
    let mx = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scaled.iter().map(|&v| (v - mx).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// Compute combined CE + KL loss and gradient `d_student_logits` for a batch of logits.
pub fn distill_loss_and_grad(
    student_logits: &[f32],
    teacher_logits: &[f32],
    targets: &[usize],
    vocab: usize,
    temperature: f32,
    alpha: f32,
) -> Result<(f32, Vec<f32>), String> {
    let steps = targets.len();
    if steps == 0 || student_logits.len() != steps * vocab || teacher_logits.len() != steps * vocab
    {
        return Err("distill shape mismatch".into());
    }
    let t = f64::from(temperature.max(1e-3));
    let a = f64::from(alpha.clamp(0.0, 1.0));
    let mut grad = vec![0.0f32; student_logits.len()];
    let mut total_loss = 0.0f64;
    let inv_n = 1.0 / steps as f64;

    for (i, &tgt) in targets.iter().enumerate() {
        let s_row = &student_logits[i * vocab..(i + 1) * vocab];
        let t_row = &teacher_logits[i * vocab..(i + 1) * vocab];
        let ps1 = softmax_temp(s_row, 1.0);
        let pst = softmax_temp(s_row, t);
        let ptt = softmax_temp(t_row, t);

        let ce = -(ps1[tgt].max(1e-12)).ln();
        let mut kl = 0.0f64;
        for j in 0..vocab {
            let pt = ptt[j].max(1e-12);
            let ps = pst[j].max(1e-12);
            kl += pt * (pt / ps).ln();
        }
        total_loss += (1.0 - a) * ce + a * t * t * kl;
        for j in 0..vocab {
            let y = if j == tgt { 1.0 } else { 0.0 };
            let g_ce = ps1[j] - y;
            let g_kl = t * (pst[j] - ptt[j]);
            grad[i * vocab + j] = (((1.0 - a) * g_ce + a * g_kl) * inv_n) as f32;
        }
    }
    Ok(((total_loss * inv_n) as f32, grad))
}
