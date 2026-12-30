//! LoRA, rsLoRA, and double-quantized 4-bit NF4 QLoRA linear adapters.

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
pub struct LoraConfig {
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    pub alpha: f32,
    pub use_rslora: bool,
}

impl LoraConfig {
    pub fn scale(&self) -> f32 {
        if self.use_rslora {
            self.alpha / (self.rank as f32).sqrt()
        } else {
            self.alpha / self.rank as f32
        }
    }
}

/// Standard LoRA / rsLoRA layer with exact `merge()` and `unmerge()`.
#[derive(Clone, Debug)]
pub struct LoraLinear {
    pub cfg: LoraConfig,
    /// Frozen base matrix `[out_features, in_features]`.
    pub base_w: Vec<f32>,
    /// Merged matrix `[out_features, in_features]` when merged.
    merged_w: Option<Vec<f32>>,
    /// Trainable `A [rank, in_features]`.
    pub a: Vec<f32>,
    /// Trainable `B [out_features, rank]`.
    pub b: Vec<f32>,
}

impl LoraLinear {
    pub fn new(cfg: LoraConfig, base_w: Vec<f32>, seed: u64) -> Result<Self, String> {
        if cfg.rank == 0 || cfg.in_features == 0 || cfg.out_features == 0 {
            return Err("LoRA dimensions must be > 0".into());
        }
        if base_w.len() != cfg.out_features * cfg.in_features {
            return Err("LoRA base weight length mismatch".into());
        }
        let mut rng = seed;
        let bound = (1.0 / cfg.in_features as f32).sqrt();
        let a = (0..cfg.rank * cfg.in_features)
            .map(|_| next_f32(&mut rng) * bound)
            .collect();
        let b = vec![0.0f32; cfg.out_features * cfg.rank];
        Ok(Self {
            cfg,
            base_w,
            merged_w: None,
            a,
            b,
        })
    }

    pub fn is_merged(&self) -> bool {
        self.merged_w.is_some()
    }

    pub fn merge(&mut self) {
        let s = self.cfg.scale();
        let (out_f, in_f, r) = (self.cfg.out_features, self.cfg.in_features, self.cfg.rank);
        let mut w = self.base_w.clone();
        for o in 0..out_f {
            for k in 0..r {
                let b_ok = s * self.b[o * r + k];
                for i in 0..in_f {
                    w[o * in_f + i] += b_ok * self.a[k * in_f + i];
                }
            }
        }
        self.merged_w = Some(w);
    }

    pub fn unmerge(&mut self) {
        self.merged_w = None;
    }

    pub fn forward(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        let (out_f, in_f, r) = (self.cfg.out_features, self.cfg.in_features, self.cfg.rank);
        if x.len() != in_f {
            return Err("LoRA input length mismatch".into());
        }
        let mut y = vec![0.0f32; out_f];
        if let Some(ref mw) = self.merged_w {
            for o in 0..out_f {
                let mut acc = 0.0f32;
                for i in 0..in_f {
                    acc += mw[o * in_f + i] * x[i];
                }
                y[o] = acc;
            }
            return Ok(y);
        }
        let s = self.cfg.scale();
        let mut h = vec![0.0f32; r];
        for k in 0..r {
            let mut acc = 0.0f32;
            for i in 0..in_f {
                acc += self.a[k * in_f + i] * x[i];
            }
            h[k] = acc;
        }
        for o in 0..out_f {
            let mut acc = 0.0f32;
            for i in 0..in_f {
                acc += self.base_w[o * in_f + i] * x[i];
            }
            let mut delta = 0.0f32;
            for k in 0..r {
                delta += self.b[o * r + k] * h[k];
            }
            y[o] = acc + s * delta;
        }
        Ok(y)
    }

    /// Update only adapters `A` and `B` using gradient `dy` w.r.t. output `y`.
    pub fn backward_update(&mut self, x: &[f32], dy: &[f32], lr: f32) -> Result<(), String> {
        let (out_f, in_f, r) = (self.cfg.out_features, self.cfg.in_features, self.cfg.rank);
        if x.len() != in_f || dy.len() != out_f {
            return Err("LoRA backward length mismatch".into());
        }
        if self.merged_w.is_some() {
            return Err("cannot train merged LoRA layer; call unmerge() first".into());
        }
        let s = self.cfg.scale();
        let mut h = vec![0.0f32; r];
        for k in 0..r {
            let mut acc = 0.0f32;
            for i in 0..in_f {
                acc += self.a[k * in_f + i] * x[i];
            }
            h[k] = acc;
        }
        let mut dh = vec![0.0f32; r];
        let mut db = vec![0.0f32; out_f * r];
        for o in 0..out_f {
            let g = s * dy[o];
            for k in 0..r {
                db[o * r + k] = g * h[k];
                dh[k] += g * self.b[o * r + k];
            }
        }
        for o in 0..out_f {
            for k in 0..r {
                self.b[o * r + k] -= lr * db[o * r + k];
            }
        }
        for k in 0..r {
            for i in 0..in_f {
                self.a[k * in_f + i] -= lr * dh[k] * x[i];
            }
        }
        Ok(())
    }
}

/// Block-wise 4-bit NF4 storage with double-quantized 8-bit block scales.
#[derive(Clone, Debug, PartialEq)]
pub struct DoubleQuantNf4 {
    pub rows: usize,
    pub cols: usize,
    pub block_size: usize,
    pub super_block_size: usize,
    /// Packed 4-bit NF4 codes (2 weights per byte).
    pub packed: Vec<u8>,
    /// Quantized per-block absmax scales (`u8` in `0..=255`).
    pub q_scales: Vec<u8>,
    /// FP32 super-scales covering `super_block_size` blocks each.
    pub super_scales: Vec<f32>,
}

impl DoubleQuantNf4 {
    pub fn quantize(
        w: &[f32],
        rows: usize,
        cols: usize,
        block_size: usize,
        super_block_size: usize,
    ) -> Result<Self, String> {
        if super_block_size == 0 {
            return Err("NF4 super_block_size must be > 0".into());
        }
        let (packed, scales) =
            simd::quantize_nf4_grouped(w, rows, cols, block_size).map_err(|e| e.to_string())?;
        let n_super = scales.len().div_ceil(super_block_size);
        let mut super_scales = Vec::with_capacity(n_super);
        let mut q_scales = vec![0u8; scales.len()];
        for (si, chunk) in scales.chunks(super_block_size).enumerate() {
            let smax = chunk.iter().copied().fold(0.0f32, f32::max);
            let ss = if smax > 0.0 { smax / 255.0 } else { 1.0 };
            super_scales.push(ss);
            for (j, &sc) in chunk.iter().enumerate() {
                q_scales[si * super_block_size + j] = (sc / ss).round().clamp(0.0, 255.0) as u8;
            }
        }
        Ok(Self {
            rows,
            cols,
            block_size,
            super_block_size,
            packed,
            q_scales,
            super_scales,
        })
    }

    pub fn dequantize_scales(&self) -> Vec<f32> {
        self.q_scales
            .iter()
            .enumerate()
            .map(|(i, &q)| q as f32 * self.super_scales[i / self.super_block_size])
            .collect()
    }

    pub fn dequantize(&self) -> Result<Vec<f32>, String> {
        let scales = self.dequantize_scales();
        simd::dequantize_nf4_grouped(
            &self.packed,
            &scales,
            self.rows,
            self.cols,
            self.block_size,
        )
        .map_err(|e| e.to_string())
    }

    pub fn storage_bytes(&self) -> usize {
        self.packed.len() + self.q_scales.len() + self.super_scales.len() * 4
    }

    pub fn compression_ratio_vs_fp16(&self) -> f64 {
        let fp16_bytes = (self.rows * self.cols * 2) as f64;
        fp16_bytes / self.storage_bytes().max(1) as f64
    }
}

/// QLoRA linear layer: frozen double-quantized 4-bit NF4 base + trainable LoRA/rsLoRA adapter.
#[derive(Clone, Debug)]
pub struct QLoraLinear {
    pub cfg: LoraConfig,
    pub base_nf4: DoubleQuantNf4,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl QLoraLinear {
    pub fn new(
        cfg: LoraConfig,
        base_w: &[f32],
        block_size: usize,
        seed: u64,
    ) -> Result<Self, String> {
        if cfg.rank == 0 || cfg.in_features == 0 || cfg.out_features == 0 {
            return Err("QLoRA dimensions must be > 0".into());
        }
        let base_nf4 =
            DoubleQuantNf4::quantize(base_w, cfg.out_features, cfg.in_features, block_size, 16)?;
        let mut rng = seed;
        let bound = (1.0 / cfg.in_features as f32).sqrt();
        let a = (0..cfg.rank * cfg.in_features)
            .map(|_| next_f32(&mut rng) * bound)
            .collect();
        let b = vec![0.0f32; cfg.out_features * cfg.rank];
        Ok(Self {
            cfg,
            base_nf4,
            a,
            b,
        })
    }

    pub fn forward(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        let (out_f, in_f, r) = (self.cfg.out_features, self.cfg.in_features, self.cfg.rank);
        if x.len() != in_f {
            return Err("QLoRA input length mismatch".into());
        }
        let scales = self.base_nf4.dequantize_scales();
        let feats = crate::cpu_features();
        let mut y = simd::matmul_nf4_f32(
            &self.base_nf4.packed,
            &scales,
            self.base_nf4.block_size,
            x,
            1,
            out_f,
            in_f,
            feats,
        )
        .map_err(|e| e.to_string())?;
        let s = self.cfg.scale();
        let mut h = vec![0.0f32; r];
        for k in 0..r {
            let mut acc = 0.0f32;
            for i in 0..in_f {
                acc += self.a[k * in_f + i] * x[i];
            }
            h[k] = acc;
        }
        for o in 0..out_f {
            let mut delta = 0.0f32;
            for k in 0..r {
                delta += self.b[o * r + k] * h[k];
            }
            y[o] += s * delta;
        }
        Ok(y)
    }

    /// Update only LoRA `A` and `B`; `base_nf4` bytes remain frozen.
    pub fn backward_update(&mut self, x: &[f32], dy: &[f32], lr: f32) -> Result<(), String> {
        let (out_f, in_f, r) = (self.cfg.out_features, self.cfg.in_features, self.cfg.rank);
        if x.len() != in_f || dy.len() != out_f {
            return Err("QLoRA backward length mismatch".into());
        }
        let s = self.cfg.scale();
        let mut h = vec![0.0f32; r];
        for k in 0..r {
            let mut acc = 0.0f32;
            for i in 0..in_f {
                acc += self.a[k * in_f + i] * x[i];
            }
            h[k] = acc;
        }
        let mut dh = vec![0.0f32; r];
        let mut db = vec![0.0f32; out_f * r];
        for o in 0..out_f {
            let g = s * dy[o];
            for k in 0..r {
                db[o * r + k] = g * h[k];
                dh[k] += g * self.b[o * r + k];
            }
        }
        for o in 0..out_f {
            for k in 0..r {
                self.b[o * r + k] -= lr * db[o * r + k];
            }
        }
        for k in 0..r {
            for i in 0..in_f {
                self.a[k * in_f + i] -= lr * dh[k] * x[i];
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lora_and_rslora_merge_unmerge_exact_parity() {
        for use_rslora in [false, true] {
            let cfg = LoraConfig {
                in_features: 16,
                out_features: 12,
                rank: 4,
                alpha: 8.0,
                use_rslora,
            };
            let mut rng = 7u64;
            let base: Vec<f32> = (0..12 * 16).map(|_| next_f32(&mut rng) * 0.5).collect();
            let mut layer = LoraLinear::new(cfg, base, 99).unwrap();
            for v in &mut layer.b {
                *v = next_f32(&mut rng) * 0.25;
            }
            let x: Vec<f32> = (0..16).map(|_| next_f32(&mut rng)).collect();
            let y_unmerged = layer.forward(&x).unwrap();
            layer.merge();
            assert!(layer.is_merged());
            let y_merged = layer.forward(&x).unwrap();
            layer.unmerge();
            assert!(!layer.is_merged());
            let y_after = layer.forward(&x).unwrap();

            let max_diff = y_unmerged
                .iter()
                .zip(&y_merged)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "use_rslora={use_rslora} max_diff={max_diff}"
            );
            let max_unmerge = y_unmerged
                .iter()
                .zip(&y_after)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(max_unmerge, 0.0);
        }
    }

    #[test]
    fn qlora_nf4_double_quant_compression_and_frozen_base_training() {
        let mut rng = 123u64;
        let (rows, cols) = (256usize, 256usize);
        let big_w: Vec<f32> = (0..rows * cols).map(|_| next_f32(&mut rng)).collect();
        let dq = DoubleQuantNf4::quantize(&big_w, rows, cols, 64, 16).unwrap();
        let ratio = dq.compression_ratio_vs_fp16();
        assert!(
            ratio >= 3.5,
            "expected >= 3.5x NF4 double-quant reduction vs FP16, got {ratio:.3}x"
        );

        let cfg = LoraConfig {
            in_features: 64,
            out_features: 64,
            rank: 4,
            alpha: 8.0,
            use_rslora: true,
        };
        let w: Vec<f32> = (0..64 * 64).map(|_| next_f32(&mut rng) * 0.2).collect();
        let mut qlora = QLoraLinear::new(cfg, &w, 64, 42).unwrap();
        let frozen_packed = qlora.base_nf4.packed.clone();
        let frozen_qscales = qlora.base_nf4.q_scales.clone();
        let frozen_super = qlora.base_nf4.super_scales.clone();

        let x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.1).sin()).collect();
        let target: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.2).cos()).collect();
        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for step in 0..25 {
            let y = qlora.forward(&x).unwrap();
            let loss: f32 = y
                .iter()
                .zip(&target)
                .map(|(a, b)| 0.5 * (a - b) * (a - b))
                .sum::<f32>()
                / 64.0;
            if step == 0 {
                first_loss = loss;
            }
            last_loss = loss;
            let dy: Vec<f32> = y
                .iter()
                .zip(&target)
                .map(|(a, b)| (a - b) / 64.0)
                .collect();
            qlora.backward_update(&x, &dy, 0.05).unwrap();
        }
        assert!(
            last_loss < first_loss * 0.5,
            "QLoRA loss did not drop: {first_loss} -> {last_loss}"
        );
        assert_eq!(qlora.base_nf4.packed, frozen_packed);
        assert_eq!(qlora.base_nf4.q_scales, frozen_qscales);
        assert_eq!(qlora.base_nf4.super_scales, frozen_super);
    }
}
