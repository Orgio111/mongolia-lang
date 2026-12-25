#![forbid(unsafe_code)]
//! Full LoRA / rsLoRA (`alpha / r` and `alpha / sqrt(r)`) and QLoRA
//! (4-bit NF4 block-quantized frozen base + double quantization + BF16 trainable
//! adapters + analytic backward through dequantized weights).

use mn_gpu::tensor_core::round_bf16;

pub const NF4_CODEBOOK: [f32; 16] = [
    -1.0,
    -0.696_192_8,
    -0.525_073_05,
    -0.394_917_5,
    -0.284_441_38,
    -0.184_773_43,
    -0.091_050_04,
    0.0,
    0.079_580_3,
    0.160_930_2,
    0.246_112_3,
    0.337_915_24,
    0.440_709_83,
    0.562_617,
    0.722_956_84,
    1.0,
];

#[derive(Clone, Debug, PartialEq)]
pub struct LoRaLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub alpha: f32,
    pub rslora: bool,
    pub base_frozen: bool,
    pub base: Vec<f32>, // [out_dim, in_dim]
    pub a: Vec<f32>,    // [rank, in_dim]
    pub b: Vec<f32>,    // [out_dim, rank]
}

impl LoRaLayer {
    pub fn new(
        base: Vec<f32>,
        out_dim: usize,
        in_dim: usize,
        rank: usize,
        alpha: f32,
        rslora: bool,
    ) -> Result<Self, String> {
        if base.len() != out_dim * in_dim || rank == 0 {
            return Err("invalid LoRA dimensions".into());
        }
        let a: Vec<f32> = (0..rank * in_dim)
            .map(|i| (((i * 17 + 5) % 19) as f32 - 9.0) * 0.05)
            .collect();
        let b = vec![0.0f32; out_dim * rank];
        Ok(Self {
            in_dim,
            out_dim,
            rank,
            alpha,
            rslora,
            base_frozen: true,
            base,
            a,
            b,
        })
    }

    pub fn scale(&self) -> f32 {
        if self.rslora {
            self.alpha / (self.rank as f32).sqrt()
        } else {
            self.alpha / self.rank as f32
        }
    }

    pub fn freeze_base(&mut self) {
        self.base_frozen = true;
    }
    pub fn unfreeze_base(&mut self) {
        self.base_frozen = false;
    }

    /// Forward: `y[batch, out] = x @ W0^T + scale * (x @ A^T) @ B^T`.
    pub fn forward(&self, x: &[f32], batch: usize) -> Vec<f32> {
        let s = self.scale();
        let mut y = vec![0.0f32; batch * self.out_dim];
        for bi in 0..batch {
            let xr = &x[bi * self.in_dim..(bi + 1) * self.in_dim];
            // h = A @ xr [rank]
            let mut h = vec![0.0f32; self.rank];
            for r in 0..self.rank {
                for c in 0..self.in_dim {
                    h[r] += self.a[r * self.in_dim + c] * xr[c];
                }
            }
            for o in 0..self.out_dim {
                let mut acc = 0.0f32;
                for c in 0..self.in_dim {
                    acc += self.base[o * self.in_dim + c] * xr[c];
                }
                let mut delta = 0.0f32;
                for r in 0..self.rank {
                    delta += self.b[o * self.rank + r] * h[r];
                }
                y[bi * self.out_dim + o] = acc + s * delta;
            }
        }
        y
    }

    /// Zero-overhead merge: `W_merged = W0 + scale * B @ A`.
    pub fn merge_into_base(&self) -> Vec<f32> {
        let s = self.scale();
        let mut merged = self.base.clone();
        for o in 0..self.out_dim {
            for r in 0..self.rank {
                let bv = s * self.b[o * self.rank + r];
                for c in 0..self.in_dim {
                    merged[o * self.in_dim + c] += bv * self.a[r * self.in_dim + c];
                }
            }
        }
        merged
    }

    /// Save checksummed adapter bytes (`MNLA\x01` + SHA-256 footer).
    pub fn save_adapter(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"MNLA\x01");
        buf.extend_from_slice(&(self.in_dim as u32).to_le_bytes());
        buf.extend_from_slice(&(self.out_dim as u32).to_le_bytes());
        buf.extend_from_slice(&(self.rank as u32).to_le_bytes());
        buf.extend_from_slice(&self.alpha.to_le_bytes());
        buf.push(u8::from(self.rslora));
        for &v in self.a.iter().chain(self.b.iter()) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let digest = mn_cache::sha256::sha256_bytes(&buf);
        buf.extend_from_slice(&digest);
        buf
    }

    pub fn load_adapter(&mut self, bytes: &[u8]) -> Result<(), String> {
        if bytes.len() < 5 + 17 + 32 || !bytes.starts_with(b"MNLA\x01") {
            return Err("invalid adapter header".into());
        }
        let (body, sig) = bytes.split_at(bytes.len() - 32);
        if sig != mn_cache::sha256::sha256_bytes(body) {
            return Err("adapter SHA-256 mismatch".into());
        }
        let in_d = u32::from_le_bytes(body[5..9].try_into().unwrap()) as usize;
        let out_d = u32::from_le_bytes(body[9..13].try_into().unwrap()) as usize;
        let r = u32::from_le_bytes(body[13..17].try_into().unwrap()) as usize;
        if in_d != self.in_dim || out_d != self.out_dim || r != self.rank {
            return Err("adapter shape mismatch".into());
        }
        self.alpha = f32::from_le_bytes(body[17..21].try_into().unwrap());
        self.rslora = body[21] != 0;
        let expect = (self.a.len() + self.b.len()) * 4;
        if body.len() - 22 != expect {
            return Err("adapter payload length mismatch".into());
        }
        let mut off = 22;
        for dst in self.a.iter_mut().chain(self.b.iter_mut()) {
            *dst = f32::from_le_bytes(body[off..off + 4].try_into().unwrap());
            off += 4;
        }
        Ok(())
    }
}

/// NF4 4-bit block-quantized frozen weights with double-quantized scales.
#[derive(Clone, Debug)]
pub struct Nf4DoubleQuant {
    pub codes: Vec<u8>,    // 2 values per byte
    pub q_scales: Vec<u8>, // quantized block absmax
    pub super_scales: Vec<f32>,
    pub block_size: usize,
    pub group_size: usize,
    pub len: usize,
}

impl Nf4DoubleQuant {
    pub fn pack(weights: &[f32], block_size: usize, group_size: usize) -> Self {
        let bs = block_size.max(1);
        let gs = group_size.max(1);
        let mut codes = vec![0u8; weights.len().div_ceil(2)];
        let mut scales = Vec::with_capacity(weights.len().div_ceil(bs));
        for (bi, chunk) in weights.chunks(bs).enumerate() {
            let absmax = chunk.iter().fold(0.0f32, |m, &w| m.max(w.abs())).max(1e-8);
            scales.push(absmax);
            for (j, &w) in chunk.iter().enumerate() {
                let norm = (w / absmax).clamp(-1.0, 1.0);
                let mut best = 0usize;
                let mut best_d = (norm - NF4_CODEBOOK[0]).abs();
                for (k, &cv) in NF4_CODEBOOK.iter().enumerate().skip(1) {
                    let d = (norm - cv).abs();
                    if d < best_d {
                        best_d = d;
                        best = k;
                    }
                }
                let idx = bi * bs + j;
                codes[idx / 2] |= (best as u8) << (4 * (idx % 2));
            }
        }
        let mut q_scales = Vec::with_capacity(scales.len());
        let mut super_scales = Vec::with_capacity(scales.len().div_ceil(gs));
        for grp in scales.chunks(gs) {
            let smax = grp.iter().copied().fold(0.0f32, f32::max).max(1e-8);
            super_scales.push(smax);
            for &s in grp {
                q_scales.push(((s / smax) * 255.0).round().clamp(0.0, 255.0) as u8);
            }
        }
        Self {
            codes,
            q_scales,
            super_scales,
            block_size: bs,
            group_size: gs,
            len: weights.len(),
        }
    }

    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.len);
        for i in 0..self.len {
            let bi = i / self.block_size;
            let gi = bi / self.group_size;
            let scale = (f32::from(self.q_scales[bi]) / 255.0) * self.super_scales[gi];
            let code = ((self.codes[i / 2] >> (4 * (i % 2))) & 0xF) as usize;
            out.push(NF4_CODEBOOK[code] * scale);
        }
        out
    }

    pub fn storage_bytes(&self) -> usize {
        self.codes.len() + self.q_scales.len() + self.super_scales.len() * 4
    }
}

/// QLoRA layer: NF4 double-quantized frozen base + BF16-rounded trainable LoRA adapters.
pub struct QLoRaLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub scale: f32,
    pub base_nf4: Nf4DoubleQuant,
    pub a_master: Vec<f32>,
    pub b_master: Vec<f32>,
}

impl QLoRaLayer {
    pub fn new(
        base: &[f32],
        out_dim: usize,
        in_dim: usize,
        rank: usize,
        alpha: f32,
    ) -> Result<Self, String> {
        if base.len() != out_dim * in_dim || rank == 0 {
            return Err("invalid QLoRA dimensions".into());
        }
        let base_nf4 = Nf4DoubleQuant::pack(base, 64, 256);
        let a_master: Vec<f32> = (0..rank * in_dim)
            .map(|i| (((i * 13 + 7) % 17) as f32 - 8.0) * 0.05)
            .collect();
        let b_master = vec![0.0f32; out_dim * rank];
        Ok(Self {
            in_dim,
            out_dim,
            rank,
            scale: alpha / rank as f32,
            base_nf4,
            a_master,
            b_master,
        })
    }

    /// Forward + analytic backward through dequantized NF4 base (`dX`, `dA`, `dB`).
    pub fn forward_backward(
        &self,
        x: &[f32],
        dy: &[f32],
        batch: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let w_deq = self.base_nf4.dequantize();
        let a_bf16: Vec<f32> = self.a_master.iter().map(|&v| round_bf16(v)).collect();
        let b_bf16: Vec<f32> = self.b_master.iter().map(|&v| round_bf16(v)).collect();

        let mut y = vec![0.0f32; batch * self.out_dim];
        let mut h_all = vec![0.0f32; batch * self.rank];
        for bi in 0..batch {
            let xr = &x[bi * self.in_dim..(bi + 1) * self.in_dim];
            let hr = &mut h_all[bi * self.rank..(bi + 1) * self.rank];
            for r in 0..self.rank {
                for c in 0..self.in_dim {
                    hr[r] += a_bf16[r * self.in_dim + c] * xr[c];
                }
            }
            for o in 0..self.out_dim {
                let mut acc = 0.0f32;
                for c in 0..self.in_dim {
                    acc += w_deq[o * self.in_dim + c] * xr[c];
                }
                let mut d = 0.0f32;
                for r in 0..self.rank {
                    d += b_bf16[o * self.rank + r] * hr[r];
                }
                y[bi * self.out_dim + o] = acc + self.scale * d;
            }
        }

        let mut dx = vec![0.0f32; batch * self.in_dim];
        let mut da = vec![0.0f32; self.rank * self.in_dim];
        let mut db = vec![0.0f32; self.out_dim * self.rank];
        for bi in 0..batch {
            let xr = &x[bi * self.in_dim..(bi + 1) * self.in_dim];
            let hr = &h_all[bi * self.rank..(bi + 1) * self.rank];
            let dyr = &dy[bi * self.out_dim..(bi + 1) * self.out_dim];
            let mut dh = vec![0.0f32; self.rank];
            for o in 0..self.out_dim {
                let g = dyr[o];
                for c in 0..self.in_dim {
                    dx[bi * self.in_dim + c] += g * w_deq[o * self.in_dim + c];
                }
                for r in 0..self.rank {
                    db[o * self.rank + r] += self.scale * g * hr[r];
                    dh[r] += self.scale * g * b_bf16[o * self.rank + r];
                }
            }
            for r in 0..self.rank {
                for c in 0..self.in_dim {
                    da[r * self.in_dim + c] += dh[r] * xr[c];
                    dx[bi * self.in_dim + c] += dh[r] * a_bf16[r * self.in_dim + c];
                }
            }
        }
        (y, dx, da, db)
    }
}
