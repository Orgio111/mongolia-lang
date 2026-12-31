//! Pre-norm causal Decoder-only Transformer with RMSNorm, RoPE, GQA/MHA attention,
//! SwiGLU FFN, numerically stable cross-entropy, analytic backprop, AdamW, and
//! incremental KV-cached decoding.

use crate::kv_cache::{KvCache, KvCacheConfig};
use mn_core::simd;

fn next_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let bits = (z ^ (z >> 31)) >> 11;
    let u = bits as f64 / ((1u64 << 53) as f64);
    (u * 2.0 - 1.0) as f32
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    pub max_seq: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
}

impl TransformerConfig {
    pub fn tiny() -> Self {
        Self {
            vocab_size: 256,
            d_model: 16,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 32,
            n_layers: 1,
            max_seq: 64,
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size == 0 || self.d_model == 0 || self.n_heads == 0 || self.n_kv_heads == 0 {
            return Err("transformer dimensions must be > 0".into());
        }
        if !self.d_model.is_multiple_of(self.n_heads) {
            return Err("d_model must be divisible by n_heads".into());
        }
        if !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return Err("n_heads must be divisible by n_kv_heads (GQA)".into());
        }
        if !(self.d_model / self.n_heads).is_multiple_of(2) {
            return Err("head_dim must be even for RoPE".into());
        }
        if self.d_ff == 0 || self.n_layers == 0 || self.max_seq == 0 {
            return Err("d_ff, n_layers, and max_seq must be > 0".into());
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0) {
            return Err("rope_theta must be finite and > 0".into());
        }
        if !(self.rms_eps.is_finite() && self.rms_eps > 0.0) {
            return Err("rms_eps must be finite and > 0".into());
        }
        Ok(())
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LayerWeights {
    pub rms1_w: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub rms2_w: Vec<f32>,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
}

impl LayerWeights {
    fn new(cfg: TransformerConfig, rng: &mut u64) -> Self {
        let d = cfg.d_model;
        let kv_d = cfg.kv_dim();
        let ff = cfg.d_ff;
        let init_mat = |rows: usize, cols: usize, r: &mut u64| -> Vec<f32> {
            let scale = (1.0 / cols as f32).sqrt() * 0.5;
            (0..rows * cols).map(|_| next_f32(r) * scale).collect()
        };
        Self {
            rms1_w: vec![1.0; d],
            wq: init_mat(d, d, rng),
            wk: init_mat(kv_d, d, rng),
            wv: init_mat(kv_d, d, rng),
            wo: init_mat(d, d, rng),
            rms2_w: vec![1.0; d],
            w_gate: init_mat(ff, d, rng),
            w_up: init_mat(ff, d, rng),
            w_down: init_mat(d, ff, rng),
        }
    }

    fn len(&self) -> usize {
        self.rms1_w.len()
            + self.wq.len()
            + self.wk.len()
            + self.wv.len()
            + self.wo.len()
            + self.rms2_w.len()
            + self.w_gate.len()
            + self.w_up.len()
            + self.w_down.len()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TransformerModel {
    pub cfg: TransformerConfig,
    pub emb: Vec<f32>,
    pub layers: Vec<LayerWeights>,
    pub rms_final: Vec<f32>,
    pub lm_head: Vec<f32>,
    pub adam_m: Vec<f32>,
    pub adam_v: Vec<f32>,
    pub step: u64,
    pub rng_state: u64,
    pub last_lr: f32,
}

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        y[r] = acc;
    }
    y
}

fn matvec_bwd(
    w: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    dy: &[f32],
    dw: &mut [f32],
    dx: &mut [f32],
) {
    for r in 0..rows {
        let g = dy[r];
        let w_row = &w[r * cols..(r + 1) * cols];
        let dw_row = &mut dw[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dw_row[c] += g * x[c];
            dx[c] += g * w_row[c];
        }
    }
}

fn rmsnorm_fwd(x: &[f32], w: &[f32], eps: f32) -> (Vec<f32>, f32) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0f32 / (ss / x.len() as f32 + eps).sqrt();
    let out = x.iter().zip(w).map(|(&xi, &wi)| xi * inv * wi).collect();
    (out, inv)
}

type ForwardCacheOutput = (Vec<Vec<f32>>, Vec<LayerCache>, Vec<Vec<f32>>, Vec<f32>);

fn rmsnorm_bwd(x: &[f32], w: &[f32], inv: f32, dy: &[f32], dw: &mut [f32], dx: &mut [f32]) {
    let d = x.len() as f32;
    let mut dot = 0.0f32;
    for i in 0..x.len() {
        dw[i] += dy[i] * x[i] * inv;
        dot += dy[i] * w[i] * x[i];
    }
    let coeff = (dot / d) * inv * inv * inv;
    for i in 0..x.len() {
        dx[i] += dy[i] * w[i] * inv - x[i] * coeff;
    }
}

fn rope_apply_inplace(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = pos as f32 * freq;
            let (s, c) = angle.sin_cos();
            let x0 = vec[base + 2 * i];
            let x1 = vec[base + 2 * i + 1];
            vec[base + 2 * i] = x0 * c - x1 * s;
            vec[base + 2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

fn rope_bwd_inplace(dvec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = pos as f32 * freq;
            let (s, c) = angle.sin_cos();
            let g0 = dvec[base + 2 * i];
            let g1 = dvec[base + 2 * i + 1];
            dvec[base + 2 * i] = g0 * c + g1 * s;
            dvec[base + 2 * i + 1] = -g0 * s + g1 * c;
        }
    }
}

#[derive(Clone, Debug)]
struct LayerCache {
    h_in: Vec<Vec<f32>>,
    xn1: Vec<Vec<f32>>,
    inv1: Vec<f32>,
    q_rot: Vec<Vec<f32>>,
    k_rot: Vec<Vec<f32>>,
    v_vec: Vec<Vec<f32>>,
    att: Vec<Vec<Vec<f32>>>, // [pos][head][0..=pos]
    ctx: Vec<Vec<f32>>,
    h_mid: Vec<Vec<f32>>,
    xn2: Vec<Vec<f32>>,
    inv2: Vec<f32>,
    gate: Vec<Vec<f32>>,
    up: Vec<Vec<f32>>,
    swiglu: Vec<Vec<f32>>,
}

impl TransformerModel {
    pub fn new(cfg: TransformerConfig, seed: u64) -> Result<Self, String> {
        cfg.validate()?;
        let mut rng = seed;
        let d = cfg.d_model;
        let v = cfg.vocab_size;
        let emb_scale = 0.25f32;
        let emb: Vec<f32> = (0..v * d).map(|_| next_f32(&mut rng) * emb_scale).collect();
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(LayerWeights::new(cfg, &mut rng));
        }
        let rms_final = vec![1.0; d];
        let head_scale = (1.0 / d as f32).sqrt() * 0.5;
        let lm_head: Vec<f32> = (0..v * d)
            .map(|_| next_f32(&mut rng) * head_scale)
            .collect();
        let n_params = emb.len()
            + layers.iter().map(LayerWeights::len).sum::<usize>()
            + rms_final.len()
            + lm_head.len();
        Ok(Self {
            cfg,
            emb,
            layers,
            rms_final,
            lm_head,
            adam_m: vec![0.0; n_params],
            adam_v: vec![0.0; n_params],
            step: 0,
            rng_state: rng,
            last_lr: 0.0,
        })
    }

    pub fn param_count(&self) -> usize {
        self.emb.len()
            + self.layers.iter().map(LayerWeights::len).sum::<usize>()
            + self.rms_final.len()
            + self.lm_head.len()
    }

    pub fn get_params(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.param_count());
        out.extend_from_slice(&self.emb);
        for l in &self.layers {
            out.extend_from_slice(&l.rms1_w);
            out.extend_from_slice(&l.wq);
            out.extend_from_slice(&l.wk);
            out.extend_from_slice(&l.wv);
            out.extend_from_slice(&l.wo);
            out.extend_from_slice(&l.rms2_w);
            out.extend_from_slice(&l.w_gate);
            out.extend_from_slice(&l.w_up);
            out.extend_from_slice(&l.w_down);
        }
        out.extend_from_slice(&self.rms_final);
        out.extend_from_slice(&self.lm_head);
        out
    }

    pub fn set_params(&mut self, flat: &[f32]) -> Result<(), String> {
        if flat.len() != self.param_count() {
            return Err("transformer param length mismatch".into());
        }
        let mut off = 0usize;
        let mut take = |dst: &mut [f32]| {
            dst.copy_from_slice(&flat[off..off + dst.len()]);
            off += dst.len();
        };
        take(&mut self.emb);
        for l in &mut self.layers {
            take(&mut l.rms1_w);
            take(&mut l.wq);
            take(&mut l.wk);
            take(&mut l.wv);
            take(&mut l.wo);
            take(&mut l.rms2_w);
            take(&mut l.w_gate);
            take(&mut l.w_up);
            take(&mut l.w_down);
        }
        take(&mut self.rms_final);
        take(&mut self.lm_head);
        Ok(())
    }

    /// Full causal forward pass returning flattened logits `[seq_len * vocab_size]`.
    pub fn forward_logits(&self, tokens: &[usize]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() || tokens.len() > self.cfg.max_seq {
            return Err("token sequence length out of range".into());
        }
        let (logits, _, _, _) = self.forward_with_cache(tokens)?;
        let mut flat = Vec::with_capacity(tokens.len() * self.cfg.vocab_size);
        for row in logits {
            flat.extend(row);
        }
        Ok(flat)
    }

    fn forward_with_cache(&self, tokens: &[usize]) -> Result<ForwardCacheOutput, String> {
        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim();
        let kv_d = self.cfg.kv_dim();
        let group = nh / nkv;
        let ff = self.cfg.d_ff;
        let seq = tokens.len();
        let scale = 1.0f32 / (hd as f32).sqrt();
        let feats = crate::cpu_features();

        let mut h: Vec<Vec<f32>> = Vec::with_capacity(seq);
        for &tok in tokens {
            if tok >= self.cfg.vocab_size {
                return Err(format!(
                    "token {tok} exceeds vocab_size {}",
                    self.cfg.vocab_size
                ));
            }
            h.push(self.emb[tok * d..(tok + 1) * d].to_vec());
        }

        let mut caches = Vec::with_capacity(self.cfg.n_layers);
        for lw in &self.layers {
            let h_in = h.clone();
            let mut xn1 = Vec::with_capacity(seq);
            let mut inv1 = Vec::with_capacity(seq);
            let mut q_rot = Vec::with_capacity(seq);
            let mut k_rot = Vec::with_capacity(seq);
            let mut v_vec = Vec::with_capacity(seq);
            for (pos, h_row) in h_in.iter().enumerate() {
                let (nx, inv) = rmsnorm_fwd(h_row, &lw.rms1_w, self.cfg.rms_eps);
                let mut q = matvec(&lw.wq, d, d, &nx);
                let mut k = matvec(&lw.wk, kv_d, d, &nx);
                let v = matvec(&lw.wv, kv_d, d, &nx);
                rope_apply_inplace(&mut q, nh, hd, pos, self.cfg.rope_theta);
                rope_apply_inplace(&mut k, nkv, hd, pos, self.cfg.rope_theta);
                xn1.push(nx);
                inv1.push(inv);
                q_rot.push(q);
                k_rot.push(k);
                v_vec.push(v);
            }
            let mut att = Vec::with_capacity(seq);
            let mut ctx = Vec::with_capacity(seq);
            let mut h_mid = Vec::with_capacity(seq);
            for pos in 0..seq {
                let mut att_pos = Vec::with_capacity(nh);
                let mut c_pos = vec![0.0f32; d];
                for hh in 0..nh {
                    let kh = hh / group;
                    let mut scores = Vec::with_capacity(pos + 1);
                    for k_row in k_rot.iter().take(pos + 1) {
                        let mut dot = 0.0f32;
                        for u in 0..hd {
                            dot += q_rot[pos][hh * hd + u] * k_row[kh * hd + u];
                        }
                        scores.push(dot * scale);
                    }
                    let probs = simd::softmax_f32(&scores, feats);
                    for (j, &p) in probs.iter().enumerate() {
                        for u in 0..hd {
                            c_pos[hh * hd + u] += p * v_vec[j][kh * hd + u];
                        }
                    }
                    att_pos.push(probs);
                }
                let attn_out = matvec(&lw.wo, d, d, &c_pos);
                let mut hm = h_in[pos].clone();
                for i in 0..d {
                    hm[i] += attn_out[i];
                }
                att.push(att_pos);
                ctx.push(c_pos);
                h_mid.push(hm);
            }
            let mut xn2 = Vec::with_capacity(seq);
            let mut inv2 = Vec::with_capacity(seq);
            let mut gate = Vec::with_capacity(seq);
            let mut up = Vec::with_capacity(seq);
            let mut swiglu = Vec::with_capacity(seq);
            let mut h_next = Vec::with_capacity(seq);
            for hm_row in &h_mid {
                let (nx, inv) = rmsnorm_fwd(hm_row, &lw.rms2_w, self.cfg.rms_eps);
                let g = matvec(&lw.w_gate, ff, d, &nx);
                let u = matvec(&lw.w_up, ff, d, &nx);
                let sw: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(&gv, &uv)| {
                        let sig = 1.0f32 / (1.0f32 + (-gv).exp());
                        gv * sig * uv
                    })
                    .collect();
                let ffo = matvec(&lw.w_down, d, ff, &sw);
                let mut hn = hm_row.clone();
                for i in 0..d {
                    hn[i] += ffo[i];
                }
                xn2.push(nx);
                inv2.push(inv);
                gate.push(g);
                up.push(u);
                swiglu.push(sw);
                h_next.push(hn);
            }
            caches.push(LayerCache {
                h_in,
                xn1,
                inv1,
                q_rot,
                k_rot,
                v_vec,
                att,
                ctx,
                h_mid,
                xn2,
                inv2,
                gate,
                up,
                swiglu,
            });
            h = h_next;
        }

        let mut h_final = Vec::with_capacity(seq);
        let mut inv_f = Vec::with_capacity(seq);
        let mut logits = Vec::with_capacity(seq);
        for h_row in &h {
            let (nx, inv) = rmsnorm_fwd(h_row, &self.rms_final, self.cfg.rms_eps);
            logits.push(matvec(&self.lm_head, self.cfg.vocab_size, d, &nx));
            h_final.push(nx);
            inv_f.push(inv);
        }
        Ok((logits, caches, h_final, inv_f))
    }

    /// Incremental single-token decode using an external [`KvCache`].
    pub fn forward_step_cached(
        &self,
        token: usize,
        pos: usize,
        kv: &mut KvCache,
    ) -> Result<Vec<f32>, String> {
        if token >= self.cfg.vocab_size {
            return Err(format!(
                "token {token} exceeds vocab_size {}",
                self.cfg.vocab_size
            ));
        }
        if pos >= self.cfg.max_seq {
            return Err("position exceeds max_seq".into());
        }
        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim();
        let kv_d = self.cfg.kv_dim();
        let group = nh / nkv;
        let ff = self.cfg.d_ff;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let feats = crate::cpu_features();

        let mut h = self.emb[token * d..(token + 1) * d].to_vec();
        for (li, lw) in self.layers.iter().enumerate() {
            let nx = simd::rmsnorm_f32(&h, &lw.rms1_w, self.cfg.rms_eps, feats)
                .map_err(|e| e.to_string())?;
            let mut q = matvec(&lw.wq, d, d, &nx);
            let mut k = matvec(&lw.wk, kv_d, d, &nx);
            let v = matvec(&lw.wv, kv_d, d, &nx);
            rope_apply_inplace(&mut q, nh, hd, pos, self.cfg.rope_theta);
            rope_apply_inplace(&mut k, nkv, hd, pos, self.cfg.rope_theta);
            kv.append(li, pos, &k, &v)?;
            let history = kv.read_layer(li)?;
            let mut ctx = vec![0.0f32; d];
            for hh in 0..nh {
                let kh = hh / group;
                let mut scores = Vec::with_capacity(history.len());
                for (_, hk, _) in &history {
                    let mut dot = 0.0f32;
                    for u in 0..hd {
                        dot += q[hh * hd + u] * hk[kh * hd + u];
                    }
                    scores.push(dot * scale);
                }
                let probs = simd::softmax_f32(&scores, feats);
                for (p, (_, _, hv)) in probs.iter().zip(&history) {
                    for u in 0..hd {
                        ctx[hh * hd + u] += *p * hv[kh * hd + u];
                    }
                }
            }
            let attn_out = matvec(&lw.wo, d, d, &ctx);
            for i in 0..d {
                h[i] += attn_out[i];
            }
            let nx2 = simd::rmsnorm_f32(&h, &lw.rms2_w, self.cfg.rms_eps, feats)
                .map_err(|e| e.to_string())?;
            let g = matvec(&lw.w_gate, ff, d, &nx2);
            let u = matvec(&lw.w_up, ff, d, &nx2);
            let sw: Vec<f32> = g
                .iter()
                .zip(&u)
                .map(|(&gv, &uv)| gv / (1.0f32 + (-gv).exp()) * uv)
                .collect();
            let ffo = matvec(&lw.w_down, d, ff, &sw);
            for i in 0..d {
                h[i] += ffo[i];
            }
        }
        let nf = simd::rmsnorm_f32(&h, &self.rms_final, self.cfg.rms_eps, feats)
            .map_err(|e| e.to_string())?;
        Ok(matvec(&self.lm_head, self.cfg.vocab_size, d, &nf))
    }

    /// Analytic forward + backward pass returning `(mean_ce_loss, flat_grads)`.
    pub fn forward_backward_ce(
        &self,
        tokens: &[usize],
        targets: &[usize],
    ) -> Result<(f32, Vec<f32>), String> {
        if tokens.is_empty() || tokens.len() != targets.len() {
            return Err("tokens and targets must be non-empty and equal length".into());
        }
        let seq = tokens.len();
        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim();
        let kv_d = self.cfg.kv_dim();
        let group = nh / nkv;
        let ff = self.cfg.d_ff;
        let v = self.cfg.vocab_size;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let (logits, caches, h_final, inv_f) = self.forward_with_cache(tokens)?;
        let mut d_emb = vec![0.0f32; self.emb.len()];
        let mut d_rms_final = vec![0.0f32; d];
        let mut d_lm_head = vec![0.0f32; self.lm_head.len()];
        let mut d_layers: Vec<LayerWeights> = self
            .layers
            .iter()
            .map(|lw| LayerWeights {
                rms1_w: vec![0.0; lw.rms1_w.len()],
                wq: vec![0.0; lw.wq.len()],
                wk: vec![0.0; lw.wk.len()],
                wv: vec![0.0; lw.wv.len()],
                wo: vec![0.0; lw.wo.len()],
                rms2_w: vec![0.0; lw.rms2_w.len()],
                w_gate: vec![0.0; lw.w_gate.len()],
                w_up: vec![0.0; lw.w_up.len()],
                w_down: vec![0.0; lw.w_down.len()],
            })
            .collect();

        // Cross-entropy loss & dlogits.
        let mut loss = 0.0f32;
        let mut dh = vec![vec![0.0f32; d]; seq];
        let inv_seq = 1.0f32 / seq as f32;
        for pos in 0..seq {
            let t = targets[pos];
            if t >= v {
                return Err(format!("target {t} exceeds vocab_size {v}"));
            }
            let row = &logits[pos];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            let mut dlogit = vec![0.0f32; v];
            for (k, &rv) in row.iter().enumerate() {
                let e = (rv - max_v).exp();
                dlogit[k] = e;
                sum += e;
            }
            let log_z = max_v + sum.max(1e-30).ln();
            loss += (log_z - row[t]) * inv_seq;
            for (k, slot) in dlogit.iter_mut().enumerate().take(v) {
                *slot = (*slot / sum.max(1e-30) - if k == t { 1.0 } else { 0.0 }) * inv_seq;
            }
            let mut d_nf = vec![0.0f32; d];
            matvec_bwd(
                &self.lm_head,
                v,
                d,
                &h_final[pos],
                &dlogit,
                &mut d_lm_head,
                &mut d_nf,
            );
            // Reconstruct pre-final-norm residual output.
            let h_pre_final: Vec<f32> = if let Some(last) = caches.last() {
                let lw = self.layers.last().unwrap();
                let ffo = matvec(&lw.w_down, d, ff, &last.swiglu[pos]);
                (0..d).map(|i| last.h_mid[pos][i] + ffo[i]).collect()
            } else {
                let tok = tokens[pos];
                self.emb[tok * d..(tok + 1) * d].to_vec()
            };
            rmsnorm_bwd(
                &h_pre_final,
                &self.rms_final,
                inv_f[pos],
                &d_nf,
                &mut d_rms_final,
                &mut dh[pos],
            );
        }

        // Backprop through transformer blocks in reverse.
        for li in (0..self.cfg.n_layers).rev() {
            let lw = &self.layers[li];
            let cache = &caches[li];
            let dlw = &mut d_layers[li];
            let mut dh_mid = vec![vec![0.0f32; d]; seq];
            for pos in 0..seq {
                let mut d_sw = vec![0.0f32; ff];
                matvec_bwd(
                    &lw.w_down,
                    d,
                    ff,
                    &cache.swiglu[pos],
                    &dh[pos],
                    &mut dlw.w_down,
                    &mut d_sw,
                );
                let mut d_g = vec![0.0f32; ff];
                let mut d_u = vec![0.0f32; ff];
                for i in 0..ff {
                    let gv = cache.gate[pos][i];
                    let uv = cache.up[pos][i];
                    let sig = 1.0f32 / (1.0f32 + (-gv).exp());
                    let silu = gv * sig;
                    let dsilu = sig * (1.0f32 + gv * (1.0f32 - sig));
                    d_u[i] = d_sw[i] * silu;
                    d_g[i] = d_sw[i] * uv * dsilu;
                }
                let mut d_xn2 = vec![0.0f32; d];
                matvec_bwd(
                    &lw.w_gate,
                    ff,
                    d,
                    &cache.xn2[pos],
                    &d_g,
                    &mut dlw.w_gate,
                    &mut d_xn2,
                );
                matvec_bwd(
                    &lw.w_up,
                    ff,
                    d,
                    &cache.xn2[pos],
                    &d_u,
                    &mut dlw.w_up,
                    &mut d_xn2,
                );
                dh_mid[pos].copy_from_slice(&dh[pos]);
                rmsnorm_bwd(
                    &cache.h_mid[pos],
                    &lw.rms2_w,
                    cache.inv2[pos],
                    &d_xn2,
                    &mut dlw.rms2_w,
                    &mut dh_mid[pos],
                );
            }

            let mut d_q = vec![vec![0.0f32; d]; seq];
            let mut d_k = vec![vec![0.0f32; kv_d]; seq];
            let mut d_v = vec![vec![0.0f32; kv_d]; seq];
            for pos in 0..seq {
                let mut d_ctx = vec![0.0f32; d];
                matvec_bwd(
                    &lw.wo,
                    d,
                    d,
                    &cache.ctx[pos],
                    &dh_mid[pos],
                    &mut dlw.wo,
                    &mut d_ctx,
                );
                for hh in 0..nh {
                    let kh = hh / group;
                    let probs = &cache.att[pos][hh];
                    let mut d_probs = vec![0.0f32; pos + 1];
                    for j in 0..=pos {
                        let mut dp = 0.0f32;
                        for u in 0..hd {
                            dp += d_ctx[hh * hd + u] * cache.v_vec[j][kh * hd + u];
                            d_v[j][kh * hd + u] += probs[j] * d_ctx[hh * hd + u];
                        }
                        d_probs[j] = dp;
                    }
                    let sum_pd: f32 = probs.iter().zip(&d_probs).map(|(&p, &dp)| p * dp).sum();
                    for j in 0..=pos {
                        let ds = probs[j] * (d_probs[j] - sum_pd) * scale;
                        for u in 0..hd {
                            d_q[pos][hh * hd + u] += ds * cache.k_rot[j][kh * hd + u];
                            d_k[j][kh * hd + u] += ds * cache.q_rot[pos][hh * hd + u];
                        }
                    }
                }
            }

            let mut dh_in = vec![vec![0.0f32; d]; seq];
            for pos in 0..seq {
                rope_bwd_inplace(&mut d_q[pos], nh, hd, pos, self.cfg.rope_theta);
                rope_bwd_inplace(&mut d_k[pos], nkv, hd, pos, self.cfg.rope_theta);
                let mut d_xn1 = vec![0.0f32; d];
                matvec_bwd(
                    &lw.wq,
                    d,
                    d,
                    &cache.xn1[pos],
                    &d_q[pos],
                    &mut dlw.wq,
                    &mut d_xn1,
                );
                matvec_bwd(
                    &lw.wk,
                    kv_d,
                    d,
                    &cache.xn1[pos],
                    &d_k[pos],
                    &mut dlw.wk,
                    &mut d_xn1,
                );
                matvec_bwd(
                    &lw.wv,
                    kv_d,
                    d,
                    &cache.xn1[pos],
                    &d_v[pos],
                    &mut dlw.wv,
                    &mut d_xn1,
                );
                dh_in[pos].copy_from_slice(&dh_mid[pos]);
                rmsnorm_bwd(
                    &cache.h_in[pos],
                    &lw.rms1_w,
                    cache.inv1[pos],
                    &d_xn1,
                    &mut dlw.rms1_w,
                    &mut dh_in[pos],
                );
            }
            dh = dh_in;
        }

        for (pos, &tok) in tokens.iter().enumerate() {
            for i in 0..d {
                d_emb[tok * d + i] += dh[pos][i];
            }
        }

        let mut flat = Vec::with_capacity(self.param_count());
        flat.extend(d_emb);
        for l in d_layers {
            flat.extend(l.rms1_w);
            flat.extend(l.wq);
            flat.extend(l.wk);
            flat.extend(l.wv);
            flat.extend(l.wo);
            flat.extend(l.rms2_w);
            flat.extend(l.w_gate);
            flat.extend(l.w_up);
            flat.extend(l.w_down);
        }
        flat.extend(d_rms_final);
        flat.extend(d_lm_head);
        Ok((loss, flat))
    }

    pub fn adamw_step(&mut self, grads: &[f32], lr: f32, weight_decay: f32) -> Result<(), String> {
        let mut params = self.get_params();
        if grads.len() != params.len() {
            return Err("adamw gradient length mismatch".into());
        }
        if grads.iter().any(|g| !g.is_finite()) {
            return Err("non-finite gradient in adamw_step".into());
        }
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        self.step = self.step.checked_add(1).ok_or("step overflow")?;
        let bc1 = 1.0f32 - beta1.powi(self.step.min(i32::MAX as u64) as i32);
        let bc2 = 1.0f32 - beta2.powi(self.step.min(i32::MAX as u64) as i32);
        for i in 0..params.len() {
            let g = grads[i];
            self.adam_m[i] = beta1 * self.adam_m[i] + (1.0 - beta1) * g;
            self.adam_v[i] = beta2 * self.adam_v[i] + (1.0 - beta2) * g * g;
            let m_hat = self.adam_m[i] / bc1;
            let v_hat = self.adam_v[i] / bc2;
            params[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + weight_decay * params[i]);
        }
        self.last_lr = lr;
        self.set_params(&params)
    }

    /// Greedy autoregressive generation backed by [`KvCache`].
    pub fn generate(
        &self,
        prompt: &[usize],
        max_new: usize,
        cache_cfg: KvCacheConfig,
    ) -> Result<Vec<usize>, String> {
        if prompt.is_empty() {
            return Err("prompt must be non-empty".into());
        }
        let mut cache = KvCache::new(cache_cfg)?;
        let mut out = prompt.to_vec();
        let mut last_logits = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            last_logits = self.forward_step_cached(tok, pos, &mut cache)?;
        }
        for step in 0..max_new {
            let pos = prompt.len() + step;
            if pos >= self.cfg.max_seq {
                break;
            }
            let next_tok = last_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(idx, _)| idx);
            out.push(next_tok);
            if step + 1 < max_new {
                last_logits = self.forward_step_cached(next_tok, pos, &mut cache)?;
            }
        }
        Ok(out)
    }

    /// Train on raw byte corpus using overlapping causal windows; returns `(initial_loss, final_loss)`.
    pub fn train_bytes(
        &mut self,
        data: &[u8],
        steps: usize,
        lr: f32,
    ) -> Result<(f32, f32), String> {
        if data.len() < 2 || steps == 0 {
            return Err("training requires >= 2 bytes and steps > 0".into());
        }
        let win = (data.len() - 1).min(self.cfg.max_seq).min(16);
        let tokens: Vec<usize> = data[..win].iter().map(|&b| b as usize).collect();
        let targets: Vec<usize> = data[1..=win].iter().map(|&b| b as usize).collect();
        let mut initial = 0.0f32;
        let mut final_loss = 0.0f32;
        for s in 0..steps {
            let (loss, grads) = self.forward_backward_ce(&tokens, &targets)?;
            if !loss.is_finite() {
                return Err("non-finite transformer loss".into());
            }
            if s == 0 {
                initial = loss;
            }
            final_loss = loss;
            self.adamw_step(&grads, lr, 0.0)?;
        }
        Ok((initial, final_loss))
    }

    pub fn eval_bytes(&self, data: &[u8]) -> Result<f32, String> {
        if data.len() < 2 {
            return Err("eval requires >= 2 bytes".into());
        }
        let win = (data.len() - 1).min(self.cfg.max_seq).min(16);
        let tokens: Vec<usize> = data[..win].iter().map(|&b| b as usize).collect();
        let targets: Vec<usize> = data[1..=win].iter().map(|&b| b as usize).collect();
        let (loss, _) = self.forward_backward_ce(&tokens, &targets)?;
        Ok(loss)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache::{KvCacheMode, KvPrecision};

    #[test]
    fn transformer_converges_on_tiny_corpus() {
        let corpus = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/tiny_test.txt"),
        )
        .unwrap();
        let mut model = TransformerModel::new(TransformerConfig::tiny(), 42).unwrap();
        let (initial, final_loss) = model.train_bytes(&corpus, 45, 0.03).unwrap();
        assert!(initial.is_finite() && final_loss.is_finite());
        assert!(
            final_loss < initial * 0.7,
            "expected loss < 0.7 * initial ({initial:.4}), got {final_loss:.4}"
        );
    }

    #[test]
    fn transformer_analytic_gradients_match_central_finite_difference() {
        let cfg = TransformerConfig {
            vocab_size: 8,
            d_model: 4,
            n_heads: 2,
            n_kv_heads: 1, // GQA!
            d_ff: 6,
            n_layers: 1,
            max_seq: 8,
            rope_theta: 100.0,
            rms_eps: 1e-5,
        };
        let model = TransformerModel::new(cfg, 7).unwrap();
        let tokens = vec![1, 3, 2];
        let targets = vec![3, 2, 5];
        let (_, analytic) = model.forward_backward_ce(&tokens, &targets).unwrap();
        let base = model.get_params();
        let eps = 1e-3f32;
        let mut max_err = 0.0f32;
        // Check a broad deterministic sample spanning emb, rms1, qkv, o, rms2, gate/up/down, final, lm_head.
        for idx in (0..base.len()).step_by(3) {
            let mut p_plus = base.clone();
            p_plus[idx] += eps;
            let mut m_plus = model.clone();
            m_plus.set_params(&p_plus).unwrap();
            let (lp, _) = m_plus.forward_backward_ce(&tokens, &targets).unwrap();

            let mut p_minus = base.clone();
            p_minus[idx] -= eps;
            let mut m_minus = model.clone();
            m_minus.set_params(&p_minus).unwrap();
            let (lm, _) = m_minus.forward_backward_ce(&tokens, &targets).unwrap();

            let fd = (lp - lm) / (2.0 * eps);
            max_err = max_err.max((fd - analytic[idx]).abs());
        }
        assert!(max_err < 1e-2, "max grad diff vs f32 FD = {max_err}");
    }

    #[test]
    fn kv_cache_contiguous_sliding_and_paged_match_uncached_forward() {
        let cfg = TransformerConfig {
            vocab_size: 32,
            d_model: 32,
            n_heads: 2,
            n_kv_heads: 1,
            d_ff: 32,
            n_layers: 2,
            max_seq: 16,
            rope_theta: 1000.0,
            rms_eps: 1e-5,
        };
        let model = TransformerModel::new(cfg, 99).unwrap();
        let prompt = vec![1, 5, 12, 7, 3, 9, 4];
        let full = model.forward_logits(&prompt).unwrap();
        let v = cfg.vocab_size;

        // Contiguous FP32 and Paged(block_size=4) FP32 must match uncached forward within 1e-5.
        for mode in [
            KvCacheMode::Contiguous,
            KvCacheMode::Paged { block_size: 4 },
        ] {
            let mut cache = KvCache::new(KvCacheConfig {
                n_layers: cfg.n_layers,
                n_kv_heads: cfg.n_kv_heads,
                head_dim: cfg.head_dim(),
                mode,
                precision: KvPrecision::Fp32,
            })
            .unwrap();
            let mut max_diff = 0.0f32;
            for (pos, &tok) in prompt.iter().enumerate() {
                let step_logits = model.forward_step_cached(tok, pos, &mut cache).unwrap();
                let uncached = &full[pos * v..(pos + 1) * v];
                for (a, b) in step_logits.iter().zip(uncached) {
                    max_diff = max_diff.max((a - b).abs());
                }
            }
            assert!(
                max_diff < 1e-5,
                "mode={mode:?} uncached vs cached max_diff={max_diff}"
            );
            if matches!(mode, KvCacheMode::Paged { .. }) {
                assert_eq!(cache.page_count(), 2); // 7 tokens with block_size=4 -> 2 pages
            }
        }

        // Compare FP32 vs BF16 vs INT8 memory and finiteness + SlidingWindow retention.
        let mut mems = Vec::new();
        for precision in [KvPrecision::Fp32, KvPrecision::Bf16, KvPrecision::Int8] {
            let mut cache = KvCache::new(KvCacheConfig {
                n_layers: cfg.n_layers,
                n_kv_heads: cfg.n_kv_heads,
                head_dim: cfg.head_dim(),
                mode: KvCacheMode::Contiguous,
                precision,
            })
            .unwrap();
            for (pos, &tok) in prompt.iter().enumerate() {
                let step_logits = model.forward_step_cached(tok, pos, &mut cache).unwrap();
                assert!(step_logits.iter().all(|x| x.is_finite()));
            }
            mems.push(cache.memory_bytes());
        }
        assert!(
            mems[1] < mems[0],
            "BF16 cache should be smaller than FP32: {mems:?}"
        );
        assert!(
            mems[2] < mems[1],
            "INT8 cache should be smaller than BF16: {mems:?}"
        );

        let mut sw = KvCache::new(KvCacheConfig {
            n_layers: cfg.n_layers,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim(),
            mode: KvCacheMode::SlidingWindow { window: 3 },
            precision: KvPrecision::Fp32,
        })
        .unwrap();
        for (pos, &tok) in prompt.iter().enumerate() {
            let step_logits = model.forward_step_cached(tok, pos, &mut sw).unwrap();
            assert!(step_logits.iter().all(|x| x.is_finite()));
        }
        assert_eq!(sw.retained_len(), 3);
    }
}
