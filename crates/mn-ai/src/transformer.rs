#![forbid(unsafe_code)]
//! Full modern pre-norm Transformer (`mn_ai::transformer`):
//! - Token Embedding + optional weight tying (`tie_embeddings`)
//! - `RMSNorm` (learnable `gamma`)
//! - `RoPE` with long-context scaling (`context_scale`)
//! - `GQA` / `MHA` Flash causal attention
//! - `SwiGLU` FFN
//! - Stable LSE Cross-Entropy + analytic backward + activation checkpointing
//! - Static/Paged KV Cache incremental decoding with exact parity

use crate::kv_cache::PagedKvCache;
use mn_gpu::backward::{
    flash_causal_attention_backward, flash_causal_attention_forward,
    fused_cross_entropy_forward_backward, matmul_backward, rmsnorm_backward, rmsnorm_forward,
    rope_apply, rope_backward, swiglu_backward, swiglu_forward,
};
use mn_gpu::optim::{clip_grad_norm, fused_adamw_step, AdamWConfig};

#[derive(Clone, Debug)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_ff: usize,
    pub rope_theta: f32,
    pub context_scale: f32,
    pub tie_embeddings: bool,
    pub checkpoint_layers: bool,
}

impl TransformerConfig {
    pub fn tiny(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            d_model: 16,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 32,
            rope_theta: 10000.0,
            context_scale: 1.0,
            tie_embeddings: true,
            checkpoint_layers: false,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim()
    }
}

fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            for j in 0..n {
                c[i * n + j] += av * b[p * n + j];
            }
        }
    }
    c
}

#[derive(Clone, Debug)]
pub struct LayerWeights {
    pub norm1: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub norm2: Vec<f32>,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct TransformerModel {
    pub cfg: TransformerConfig,
    pub emb: Vec<f32>, // [vocab, d_model]
    pub layers: Vec<LayerWeights>,
    pub final_norm: Vec<f32>,
    pub head_untied: Vec<f32>, // used only when !tie_embeddings
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub step: u64,
}

fn pseudo_init(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let u = ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
            ((u - 0.5) * 2.0) as f32 * scale
        })
        .collect()
}

struct LayerAct {
    x_in: Vec<f32>,
    n1: Vec<f32>,
    q_raw: Vec<f32>,
    k_raw: Vec<f32>,
    q_rot: Vec<f32>,
    k_rot: Vec<f32>,
    v: Vec<f32>,
    attn_o: Vec<f32>,
    lse: Vec<f32>,
    res1: Vec<f32>,
    n2: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    sw: Vec<f32>,
}

impl TransformerModel {
    pub fn new(cfg: TransformerConfig, seed: u64) -> Result<Self, String> {
        if !cfg.d_model.is_multiple_of(cfg.n_heads)
            || !cfg.n_heads.is_multiple_of(cfg.n_kv_heads)
            || !(cfg.d_model / cfg.n_heads).is_multiple_of(2)
        {
            return Err(
                "invalid Transformer dims (d_model % n_heads, n_heads % n_kv_heads, even head_dim)"
                    .into(),
            );
        }
        let mut s = seed;
        let d = cfg.d_model;
        let kv = cfg.kv_dim();
        let ff = cfg.d_ff;
        let scale = 1.0 / (d as f32).sqrt();
        let emb = pseudo_init(&mut s, cfg.vocab_size * d, scale);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(LayerWeights {
                norm1: vec![1.0; d],
                wq: pseudo_init(&mut s, d * d, scale),
                wk: pseudo_init(&mut s, d * kv, scale),
                wv: pseudo_init(&mut s, d * kv, scale),
                wo: pseudo_init(&mut s, d * d, scale),
                norm2: vec![1.0; d],
                w_gate: pseudo_init(&mut s, d * ff, scale),
                w_up: pseudo_init(&mut s, d * ff, scale),
                w_down: pseudo_init(&mut s, ff * d, 1.0 / (ff as f32).sqrt()),
            });
        }
        let final_norm = vec![1.0; d];
        let head_untied = if cfg.tie_embeddings {
            Vec::new()
        } else {
            pseudo_init(&mut s, d * cfg.vocab_size, scale)
        };
        let n_params = Self::count_params(&cfg);
        Ok(Self {
            cfg,
            emb,
            layers,
            final_norm,
            head_untied,
            m: vec![0.0; n_params],
            v: vec![0.0; n_params],
            step: 0,
        })
    }

    pub fn count_params(cfg: &TransformerConfig) -> usize {
        let d = cfg.d_model;
        let kv = cfg.kv_dim();
        let ff = cfg.d_ff;
        let per_layer = d + d * d + d * kv + d * kv + d * d + d + d * ff + d * ff + ff * d;
        cfg.vocab_size * d
            + cfg.n_layers * per_layer
            + d
            + if cfg.tie_embeddings {
                0
            } else {
                d * cfg.vocab_size
            }
    }

    pub fn flatten_params(&self) -> (Vec<f32>, Vec<bool>) {
        let mut w = Vec::new();
        let mut mask = Vec::new();
        let mut push = |sl: &[f32], wd: bool| {
            w.extend_from_slice(sl);
            mask.extend(std::iter::repeat_n(wd, sl.len()));
        };
        push(&self.emb, true);
        for l in &self.layers {
            push(&l.norm1, false);
            push(&l.wq, true);
            push(&l.wk, true);
            push(&l.wv, true);
            push(&l.wo, true);
            push(&l.norm2, false);
            push(&l.w_gate, true);
            push(&l.w_up, true);
            push(&l.w_down, true);
        }
        push(&self.final_norm, false);
        if !self.cfg.tie_embeddings {
            push(&self.head_untied, true);
        }
        (w, mask)
    }

    pub fn load_flat_params(&mut self, w: &[f32]) {
        let mut off = 0usize;
        let mut take = |dst: &mut [f32]| {
            let n = dst.len();
            dst.copy_from_slice(&w[off..off + n]);
            off += n;
        };
        take(&mut self.emb);
        for l in &mut self.layers {
            take(&mut l.norm1);
            take(&mut l.wq);
            take(&mut l.wk);
            take(&mut l.wv);
            take(&mut l.wo);
            take(&mut l.norm2);
            take(&mut l.w_gate);
            take(&mut l.w_up);
            take(&mut l.w_down);
        }
        take(&mut self.final_norm);
        if !self.cfg.tie_embeddings {
            take(&mut self.head_untied);
        }
    }

    fn head_matrix_t(&self) -> Vec<f32> {
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        if self.cfg.tie_embeddings {
            // emb is [V, D], transpose to [D, V]
            let mut ht = vec![0.0f32; d * v];
            for row in 0..v {
                for col in 0..d {
                    ht[col * v + row] = self.emb[row * d + col];
                }
            }
            ht
        } else {
            self.head_untied.clone()
        }
    }

    fn forward_layer(&self, l: &LayerWeights, x: &[f32], seq: usize) -> (Vec<f32>, LayerAct) {
        let d = self.cfg.d_model;
        let kv = self.cfg.kv_dim();
        let nh = self.cfg.n_heads;
        let nkvh = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim();
        let ff = self.cfg.d_ff;

        let n1 = rmsnorm_forward(x, &l.norm1, seq, d, 1e-5).unwrap();
        let q_raw = matmul(&n1, &l.wq, seq, d, d);
        let k_raw = matmul(&n1, &l.wk, seq, d, kv);
        let v = matmul(&n1, &l.wv, seq, d, kv);
        let q_rot = rope_apply(
            &q_raw,
            seq,
            nh,
            hd,
            0,
            self.cfg.rope_theta,
            self.cfg.context_scale,
            false,
        )
        .unwrap();
        let k_rot = rope_apply(
            &k_raw,
            seq,
            nkvh,
            hd,
            0,
            self.cfg.rope_theta,
            self.cfg.context_scale,
            false,
        )
        .unwrap();
        let (attn_o, lse) =
            flash_causal_attention_forward(&q_rot, &k_rot, &v, seq, nh, nkvh, hd).unwrap();
        let ao = matmul(&attn_o, &l.wo, seq, d, d);
        let res1: Vec<f32> = x.iter().zip(ao).map(|(a, b)| a + b).collect();
        let n2 = rmsnorm_forward(&res1, &l.norm2, seq, d, 1e-5).unwrap();
        let gate = matmul(&n2, &l.w_gate, seq, d, ff);
        let up = matmul(&n2, &l.w_up, seq, d, ff);
        let sw = swiglu_forward(&gate, &up).unwrap();
        let ffn_out = matmul(&sw, &l.w_down, seq, ff, d);
        let out: Vec<f32> = res1.iter().zip(ffn_out).map(|(a, b)| a + b).collect();
        (
            out,
            LayerAct {
                x_in: x.to_vec(),
                n1,
                q_raw,
                k_raw,
                q_rot,
                k_rot,
                v,
                attn_o,
                lse,
                res1,
                n2,
                gate,
                up,
                sw,
            },
        )
    }

    pub fn forward(&self, tokens: &[usize]) -> Vec<f32> {
        let seq = tokens.len();
        let d = self.cfg.d_model;
        let mut x = vec![0.0f32; seq * d];
        for (t, &tok) in tokens.iter().enumerate() {
            x[t * d..(t + 1) * d].copy_from_slice(&self.emb[tok * d..(tok + 1) * d]);
        }
        for l in &self.layers {
            x = self.forward_layer(l, &x, seq).0;
        }
        let fn_out = rmsnorm_forward(&x, &self.final_norm, seq, d, 1e-5).unwrap();
        let ht = self.head_matrix_t();
        matmul(&fn_out, &ht, seq, d, self.cfg.vocab_size)
    }

    /// Incremental forward using `PagedKvCache`. Exact match with `forward(full_tokens)`.
    pub fn forward_cached(
        &self,
        cache: &mut PagedKvCache,
        seq_id: usize,
        tokens: &[usize],
        pos_offset: usize,
    ) -> Result<Vec<f32>, String> {
        let seq = tokens.len();
        let d = self.cfg.d_model;
        let kv = self.cfg.kv_dim();
        let nh = self.cfg.n_heads;
        let nkvh = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim();
        let ff = self.cfg.d_ff;
        let scale = 1.0 / (hd as f64).sqrt();
        let group = nh / nkvh;

        let mut x = vec![0.0f32; seq * d];
        for (t, &tok) in tokens.iter().enumerate() {
            x[t * d..(t + 1) * d].copy_from_slice(&self.emb[tok * d..(tok + 1) * d]);
        }

        for (li, l) in self.layers.iter().enumerate() {
            let n1 = rmsnorm_forward(&x, &l.norm1, seq, d, 1e-5).unwrap();
            let q_raw = matmul(&n1, &l.wq, seq, d, d);
            let k_raw = matmul(&n1, &l.wk, seq, d, kv);
            let v_new = matmul(&n1, &l.wv, seq, d, kv);
            let q_rot = rope_apply(
                &q_raw,
                seq,
                nh,
                hd,
                pos_offset,
                self.cfg.rope_theta,
                self.cfg.context_scale,
                false,
            )
            .unwrap();
            let k_rot = rope_apply(
                &k_raw,
                seq,
                nkvh,
                hd,
                pos_offset,
                self.cfg.rope_theta,
                self.cfg.context_scale,
                false,
            )
            .unwrap();

            for t in 0..seq {
                cache.append(
                    seq_id,
                    li,
                    pos_offset + t,
                    &k_rot[t * kv..(t + 1) * kv],
                    &v_new[t * kv..(t + 1) * kv],
                )?;
            }
            let total_len = pos_offset + seq;
            let (k_all, v_all) = cache.fetch_all(seq_id, li, total_len)?;

            let mut attn_o = vec![0.0f32; seq * d];
            for t in 0..seq {
                let abs_pos = pos_offset + t;
                for h in 0..nh {
                    let kvh = h / group;
                    let q_off = t * d + h * hd;
                    let mut m = f64::NEG_INFINITY;
                    let mut den = 0.0f64;
                    let mut acc = vec![0.0f64; hd];
                    for s in 0..=abs_pos {
                        let k_off = s * kv + kvh * hd;
                        let mut dot = 0.0f64;
                        for dim in 0..hd {
                            dot += f64::from(q_rot[q_off + dim]) * f64::from(k_all[k_off + dim]);
                        }
                        let sc = dot * scale;
                        let m_new = m.max(sc);
                        let alpha = (m - m_new).exp();
                        let beta = (sc - m_new).exp();
                        den = den * alpha + beta;
                        for dim in 0..hd {
                            acc[dim] = acc[dim] * alpha + beta * f64::from(v_all[k_off + dim]);
                        }
                        m = m_new;
                    }
                    for dim in 0..hd {
                        attn_o[q_off + dim] = (acc[dim] / den) as f32;
                    }
                }
            }
            let ao = matmul(&attn_o, &l.wo, seq, d, d);
            let res1: Vec<f32> = x.iter().zip(ao).map(|(a, b)| a + b).collect();
            let n2 = rmsnorm_forward(&res1, &l.norm2, seq, d, 1e-5).unwrap();
            let gate = matmul(&n2, &l.w_gate, seq, d, ff);
            let up = matmul(&n2, &l.w_up, seq, d, ff);
            let sw = swiglu_forward(&gate, &up).unwrap();
            let ffn_out = matmul(&sw, &l.w_down, seq, ff, d);
            x = res1.iter().zip(ffn_out).map(|(a, b)| a + b).collect();
        }
        let fn_out = rmsnorm_forward(&x, &self.final_norm, seq, d, 1e-5).unwrap();
        let ht = self.head_matrix_t();
        Ok(matmul(&fn_out, &ht, seq, d, self.cfg.vocab_size))
    }

    /// Run one full forward+backward pass, returning `(loss, flat_grads, peak_saved_activation_bytes)`.
    pub fn forward_backward(&self, tokens: &[usize], targets: &[usize]) -> (f32, Vec<f32>, usize) {
        let seq = tokens.len();
        let d = self.cfg.d_model;
        let kv = self.cfg.kv_dim();
        let nh = self.cfg.n_heads;
        let nkvh = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim();
        let ff = self.cfg.d_ff;
        let v = self.cfg.vocab_size;

        let mut x0 = vec![0.0f32; seq * d];
        for (t, &tok) in tokens.iter().enumerate() {
            x0[t * d..(t + 1) * d].copy_from_slice(&self.emb[tok * d..(tok + 1) * d]);
        }

        // Save either full LayerAct or just layer inputs (activation checkpointing!).
        let mut layer_inputs = Vec::with_capacity(self.cfg.n_layers);
        let mut saved_acts: Vec<Option<LayerAct>> = Vec::with_capacity(self.cfg.n_layers);
        let mut cur = x0;
        let mut saved_bytes = 0usize;
        for l in &self.layers {
            layer_inputs.push(cur.clone());
            let (next, act) = self.forward_layer(l, &cur, seq);
            if self.cfg.checkpoint_layers {
                saved_bytes += cur.len() * 4;
                saved_acts.push(None);
            } else {
                saved_bytes += (act.x_in.len()
                    + act.n1.len()
                    + act.q_raw.len()
                    + act.k_raw.len()
                    + act.q_rot.len()
                    + act.k_rot.len()
                    + act.v.len()
                    + act.attn_o.len()
                    + act.lse.len()
                    + act.res1.len()
                    + act.n2.len()
                    + act.gate.len()
                    + act.up.len()
                    + act.sw.len())
                    * 4;
                saved_acts.push(Some(act));
            }
            cur = next;
        }
        let fn_out = rmsnorm_forward(&cur, &self.final_norm, seq, d, 1e-5).unwrap();
        let ht = self.head_matrix_t();
        let logits = matmul(&fn_out, &ht, seq, d, v);
        let (loss, dlogits) = fused_cross_entropy_forward_backward(&logits, targets, v).unwrap();

        let (dfn_out, dht, _) = matmul_backward(&fn_out, &ht, &dlogits, seq, d, v).unwrap();
        let (mut dx, dfinal_norm) =
            rmsnorm_backward(&cur, &self.final_norm, &dfn_out, seq, d, 1e-5).unwrap();

        let mut g_layers = Vec::with_capacity(self.cfg.n_layers);
        for li in (0..self.cfg.n_layers).rev() {
            let l = &self.layers[li];
            let act = if let Some(a) = saved_acts[li].take() {
                a
            } else {
                // Recompute interior activations during backward!
                self.forward_layer(l, &layer_inputs[li], seq).1
            };
            let (dsw, dw_down, _) = matmul_backward(&act.sw, &l.w_down, &dx, seq, ff, d).unwrap();
            let (dgate, dup) = swiglu_backward(&act.gate, &act.up, &dsw).unwrap();
            let (dn2_g, dw_gate, _) =
                matmul_backward(&act.n2, &l.w_gate, &dgate, seq, d, ff).unwrap();
            let (dn2_u, dw_up, _) = matmul_backward(&act.n2, &l.w_up, &dup, seq, d, ff).unwrap();
            let dn2: Vec<f32> = dn2_g.iter().zip(dn2_u).map(|(a, b)| a + b).collect();
            let (dres1_n, dnorm2) =
                rmsnorm_backward(&act.res1, &l.norm2, &dn2, seq, d, 1e-5).unwrap();
            let dres1: Vec<f32> = dx.iter().zip(dres1_n).map(|(a, b)| a + b).collect();

            let (dao, dwo, _) = matmul_backward(&act.attn_o, &l.wo, &dres1, seq, d, d).unwrap();
            let (dq_rot, dk_rot, dv) = flash_causal_attention_backward(
                &act.q_rot,
                &act.k_rot,
                &act.v,
                &act.attn_o,
                &act.lse,
                &dao,
                seq,
                nh,
                nkvh,
                hd,
            )
            .unwrap();
            let (dq_raw, dk_raw) = rope_backward(
                &dq_rot,
                &dk_rot,
                seq,
                nh,
                nkvh,
                hd,
                0,
                self.cfg.rope_theta,
                self.cfg.context_scale,
            )
            .unwrap();
            let (dn1_q, dwq, _) = matmul_backward(&act.n1, &l.wq, &dq_raw, seq, d, d).unwrap();
            let (dn1_k, dwk, _) = matmul_backward(&act.n1, &l.wk, &dk_raw, seq, d, kv).unwrap();
            let (dn1_v, dwv, _) = matmul_backward(&act.n1, &l.wv, &dv, seq, d, kv).unwrap();
            let dn1: Vec<f32> = (0..dn1_q.len())
                .map(|i| dn1_q[i] + dn1_k[i] + dn1_v[i])
                .collect();
            let (dx_in_n, dnorm1) =
                rmsnorm_backward(&act.x_in, &l.norm1, &dn1, seq, d, 1e-5).unwrap();
            dx = dres1.iter().zip(dx_in_n).map(|(a, b)| a + b).collect();
            g_layers.push((dnorm1, dwq, dwk, dwv, dwo, dnorm2, dw_gate, dw_up, dw_down));
        }
        g_layers.reverse();

        let mut demb = vec![0.0f32; v * d];
        for (t, &tok) in tokens.iter().enumerate() {
            for col in 0..d {
                demb[tok * d + col] += dx[t * d + col];
            }
        }
        if self.cfg.tie_embeddings {
            for row in 0..v {
                for col in 0..d {
                    demb[row * d + col] += dht[col * v + row];
                }
            }
        }
        let mut flat = Vec::with_capacity(self.m.len());
        flat.extend_from_slice(&demb);
        for (dn1, dwq, dwk, dwv, dwo, dn2, dwg, dwu, dwd) in g_layers {
            flat.extend_from_slice(&dn1);
            flat.extend_from_slice(&dwq);
            flat.extend_from_slice(&dwk);
            flat.extend_from_slice(&dwv);
            flat.extend_from_slice(&dwo);
            flat.extend_from_slice(&dn2);
            flat.extend_from_slice(&dwg);
            flat.extend_from_slice(&dwu);
            flat.extend_from_slice(&dwd);
        }
        flat.extend_from_slice(&dfinal_norm);
        if !self.cfg.tie_embeddings {
            flat.extend_from_slice(&dht);
        }
        (loss, flat, saved_bytes)
    }

    pub fn train_step(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        cfg: &AdamWConfig,
    ) -> Result<f32, String> {
        let (loss, mut grads, _) = self.forward_backward(tokens, targets);
        clip_grad_norm(&mut grads, cfg.max_grad_norm);
        let (mut w, mask) = self.flatten_params();
        self.step += 1;
        fused_adamw_step(
            &mut w,
            &grads,
            &mut self.m,
            &mut self.v,
            &mask,
            self.step,
            cfg,
        )
        .map_err(|e| e.to_string())?;
        self.load_flat_params(&w);
        Ok(loss)
    }

    /// Greedy autoregressive generation using `PagedKvCache`.
    pub fn generate(
        &self,
        prompt: &[usize],
        max_new: usize,
        prec: crate::kv_cache::KvPrecision,
    ) -> Result<Vec<usize>, String> {
        let mut cache = PagedKvCache::new(self.cfg.n_layers, self.cfg.kv_dim(), 16, prec);
        let mut tokens = prompt.to_vec();
        let logits = self.forward_cached(&mut cache, 0, prompt, 0)?;
        let v = self.cfg.vocab_size;
        let mut next = argmax(&logits[(prompt.len() - 1) * v..]);
        tokens.push(next);
        for _ in 1..max_new {
            let pos = tokens.len() - 1;
            let step_logits = self.forward_cached(&mut cache, 0, &[next], pos)?;
            next = argmax(&step_logits);
            tokens.push(next);
        }
        Ok(tokens)
    }
}

fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}
