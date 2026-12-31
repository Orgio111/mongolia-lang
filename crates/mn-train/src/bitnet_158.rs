//! BitNet 1.58b ternary linear layer using 2-bit packed `mn_core::simd` kernels
//! and Straight-Through Estimator (STE) quantization-aware training.

use mn_core::simd;

#[derive(Clone, Debug)]
pub struct BitLinear158 {
    pub out_features: usize,
    pub in_features: usize,
    /// Full-precision master weights updated during STE QAT.
    pub master: Vec<f32>,
    /// 2-bit packed ternary codes (`4 weights / byte`).
    pub packed: Vec<u8>,
    /// Per-row absmean scales.
    pub scales: Vec<f32>,
}

impl BitLinear158 {
    pub fn from_master(
        out_features: usize,
        in_features: usize,
        master: Vec<f32>,
    ) -> Result<Self, String> {
        if master.len() != out_features * in_features {
            return Err("BitLinear158 master weight shape mismatch".into());
        }
        let (packed, scales) = simd::quantize_ternary_packed(&master, out_features, in_features)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            out_features,
            in_features,
            master,
            packed,
            scales,
        })
    }

    pub fn repack(&mut self) -> Result<(), String> {
        let (packed, scales) =
            simd::quantize_ternary_packed(&self.master, self.out_features, self.in_features)
                .map_err(|e| e.to_string())?;
        self.packed = packed;
        self.scales = scales;
        Ok(())
    }

    /// Packed ternary matrix multiply via `mn_core::simd::matmul_ternary_f32`.
    pub fn forward_packed(&self, x: &[f32], batch: usize) -> Result<Vec<f32>, String> {
        let feats = crate::cpu_features();
        simd::matmul_ternary_f32(
            &self.packed,
            &self.scales,
            x,
            batch,
            self.out_features,
            self.in_features,
            feats,
        )
        .map_err(|e| e.to_string())
    }

    /// Reference FP32 ternary matmul using unpacked `{-1, 0, +1}` codes * row scale.
    pub fn forward_reference(&self, x: &[f32], batch: usize) -> Result<Vec<f32>, String> {
        let codes = simd::unpack_ternary(&self.packed, self.out_features * self.in_features)
            .map_err(|e| e.to_string())?;
        let mut y = vec![0.0f32; batch * self.out_features];
        for r in 0..batch {
            for o in 0..self.out_features {
                let mut acc = 0.0f32;
                for c in 0..self.in_features {
                    acc += x[r * self.in_features + c] * codes[o * self.in_features + c] as f32;
                }
                y[r * self.out_features + o] = acc * self.scales[o];
            }
        }
        Ok(y)
    }

    /// Straight-Through Estimator (STE) QAT backward/update step on master weights.
    pub fn ste_update(&mut self, x: &[f32], dy: &[f32], lr: f32) -> Result<(), String> {
        if x.len() != self.in_features || dy.len() != self.out_features {
            return Err("BitLinear158 STE input mismatch".into());
        }
        for o in 0..self.out_features {
            let g = dy[o];
            for c in 0..self.in_features {
                self.master[o * self.in_features + c] -= lr * g * x[c];
            }
        }
        self.repack()
    }

    pub fn packed_storage_bytes(&self) -> usize {
        self.packed.len() + self.scales.len() * std::mem::size_of::<f32>()
    }

    pub fn compression_ratio_vs_fp32(&self) -> f64 {
        let fp32 = (self.out_features * self.in_features * std::mem::size_of::<f32>()) as f64;
        fp32 / self.packed_storage_bytes().max(1) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mn_core::engine::gpu_emitters::{
        emit_cuda, emit_wgsl, validate_cuda_structure, validate_wgsl_structure, GpuKernelKind,
    };

    #[test]
    fn bitnet_158_compression_parity_ste_and_gpu_emitters() {
        let (rows, cols) = (128usize, 256usize);
        let mut s = 77u64;
        let master: Vec<f32> = (0..rows * cols)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect();
        let layer = BitLinear158::from_master(rows, cols, master).unwrap();
        let ratio = layer.compression_ratio_vs_fp32();
        assert!(
            ratio >= 14.0,
            "expected >= 14x BitNet 1.58b compression vs FP32, got {ratio:.2}x"
        );

        let x: Vec<f32> = (0..2 * cols).map(|i| ((i as f32) * 0.03).sin()).collect();
        let y_packed = layer.forward_packed(&x, 2).unwrap();
        let y_ref = layer.forward_reference(&x, 2).unwrap();
        let max_diff = y_packed
            .iter()
            .zip(&y_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "packed vs ref max_diff={max_diff}");

        // STE QAT reduces loss on a tiny layer.
        let mut tiny = BitLinear158::from_master(
            4,
            8,
            vec![
                0.4, -0.3, 0.0, 0.5, -0.2, 0.1, 0.3, -0.4, -0.1, 0.6, 0.2, -0.5, 0.0, 0.3, -0.2,
                0.1, 0.2, 0.1, -0.6, 0.4, 0.3, -0.2, 0.0, 0.5, -0.5, 0.2, 0.4, 0.0, 0.1, 0.3, -0.3,
                0.2,
            ],
        )
        .unwrap();
        let tx = vec![1.0, -0.5, 0.25, 0.75, -1.0, 0.5, 0.1, -0.2];
        let target = vec![2.0, -1.5, 1.0, -0.5];
        let mut init_loss = 0.0f32;
        let mut final_loss = 0.0f32;
        for step in 0..30 {
            let y = tiny.forward_packed(&tx, 1).unwrap();
            let loss: f32 = y
                .iter()
                .zip(&target)
                .map(|(a, b)| 0.5 * (a - b) * (a - b))
                .sum();
            if step == 0 {
                init_loss = loss;
            }
            final_loss = loss;
            let dy: Vec<f32> = y.iter().zip(&target).map(|(a, b)| a - b).collect();
            tiny.ste_update(&tx, &dy, 0.05).unwrap();
        }
        assert!(
            final_loss < init_loss,
            "STE QAT did not reduce loss: {init_loss} -> {final_loss}"
        );

        let wgsl = emit_wgsl(GpuKernelKind::BitNetTernary);
        let cuda = emit_cuda(GpuKernelKind::BitNetTernary);
        validate_wgsl_structure(&wgsl).unwrap();
        validate_cuda_structure(&cuda).unwrap();
    }
}
