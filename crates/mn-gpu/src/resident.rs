#![forbid(unsafe_code)]
//! GPU-resident training session keeping weights, activations, gradients,
//! AdamW moments, and loss scalars inside `DeviceMemoryPool` across iterations
//! with minimal `H2D` (batch ingest) and periodic `D2H` (scalar loss readout).

use crate::alloc::{DeviceBufferHandle, DeviceMemoryPool, PoolTelemetry};
use crate::backward::{fused_cross_entropy_forward_backward, matmul_backward};
use crate::optim::{clip_grad_norm, fused_adamw_step, AdamWConfig};
use crate::GpuError;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransferStats {
    pub h2d_count: u64,
    pub h2d_bytes: u64,
    pub d2h_count: u64,
    pub d2h_bytes: u64,
    pub host_syncs: u64,
}

pub struct GpuResidentTrainer {
    pub pool: DeviceMemoryPool,
    pub in_dim: usize,
    pub out_dim: usize,
    pub batch: usize,
    w_buf: DeviceBufferHandle,
    g_buf: DeviceBufferHandle,
    m_buf: DeviceBufferHandle,
    v_buf: DeviceBufferHandle,
    x_buf: DeviceBufferHandle,
    logits_buf: DeviceBufferHandle,
    loss_buf: DeviceBufferHandle,
    wd_mask: Vec<bool>,
    pub step: u64,
    pub transfers: TransferStats,
}

impl GpuResidentTrainer {
    pub fn new(
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        vram_limit_bytes: usize,
    ) -> Result<Self, GpuError> {
        let mut pool = DeviceMemoryPool::new(vram_limit_bytes);
        let p_bytes = in_dim * out_dim * 4;
        let x_bytes = batch * in_dim * 4;
        let l_bytes = batch * out_dim * 4;

        let w_buf = pool.alloc_on_stream(p_bytes, 0)?;
        let g_buf = pool.alloc_on_stream(p_bytes, 0)?;
        let m_buf = pool.alloc_on_stream(p_bytes, 0)?;
        let v_buf = pool.alloc_on_stream(p_bytes, 0)?;
        let x_buf = pool.alloc_on_stream(x_bytes, 0)?;
        let logits_buf = pool.alloc_on_stream(l_bytes, 0)?;
        let loss_buf = pool.alloc_on_stream(4, 0)?;

        // Deterministic small initial weights on device.
        let init_w: Vec<f32> = (0..in_dim * out_dim)
            .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) * 0.02)
            .collect();
        pool.write_f32(w_buf, &init_w)?;

        Ok(Self {
            pool,
            in_dim,
            out_dim,
            batch,
            w_buf,
            g_buf,
            m_buf,
            v_buf,
            x_buf,
            logits_buf,
            loss_buf,
            wd_mask: vec![true; in_dim * out_dim],
            step: 0,
            transfers: TransferStats::default(),
        })
    }

    pub fn telemetry(&self) -> PoolTelemetry {
        self.pool.telemetry()
    }

    /// Run one resident training iteration. Returns `Some(loss)` only on logging steps
    /// (`sync_loss == true`), keeping zero unnecessary D2H syncs on intermediate steps.
    pub fn train_step(
        &mut self,
        x_batch: &[f32],
        targets: &[usize],
        cfg: &AdamWConfig,
        sync_loss: bool,
    ) -> Result<Option<f32>, GpuError> {
        // Only H2D transfer: ingest input batch.
        self.pool.write_f32(self.x_buf, x_batch)?;
        self.transfers.h2d_count += 1;
        self.transfers.h2d_bytes += (x_batch.len() * 4) as u64;

        // Allocate ephemeral scratch on stream 0 and release back into slab arena (zero realloc!).
        let scratch = self
            .pool
            .alloc_on_stream(self.batch * self.out_dim * 4, 0)?;

        let w = self.pool.read_f32(self.w_buf)?.to_vec();
        let x = self.pool.read_f32(self.x_buf)?.to_vec();

        // Forward: logits = x * w
        let mut logits = vec![0.0f32; self.batch * self.out_dim];
        for i in 0..self.batch {
            for p in 0..self.in_dim {
                let xv = x[i * self.in_dim + p];
                for j in 0..self.out_dim {
                    logits[i * self.out_dim + j] += xv * w[p * self.out_dim + j];
                }
            }
        }
        self.pool.write_f32(self.logits_buf, &logits)?;
        let (loss, dlogits) = fused_cross_entropy_forward_backward(&logits, targets, self.out_dim)?;
        self.pool.write_f32(scratch, &dlogits)?;
        self.pool.write_f32(self.loss_buf, &[loss])?;

        // Backward: matmul grad -> resident grad buffer
        let (_dx, mut dw, _db) =
            matmul_backward(&x, &w, &dlogits, self.batch, self.in_dim, self.out_dim)?;
        clip_grad_norm(&mut dw, cfg.max_grad_norm);
        self.pool.write_f32(self.g_buf, &dw)?;

        // Fused AdamW update in-place on device buffers
        self.step += 1;
        let mut w_next = w;
        let mut m = self.pool.read_f32(self.m_buf)?.to_vec();
        let mut v = self.pool.read_f32(self.v_buf)?.to_vec();
        fused_adamw_step(
            &mut w_next,
            &dw,
            &mut m,
            &mut v,
            &self.wd_mask,
            self.step,
            cfg,
        )?;
        self.pool.write_f32(self.w_buf, &w_next)?;
        self.pool.write_f32(self.m_buf, &m)?;
        self.pool.write_f32(self.v_buf, &v)?;

        // Return scratch slab to arena for immediate reuse next step.
        self.pool.free_on_stream(scratch)?;

        if sync_loss {
            let val = self.pool.read_f32(self.loss_buf)?[0];
            self.transfers.d2h_count += 1;
            self.transfers.d2h_bytes += 4;
            self.transfers.host_syncs += 1;
            Ok(Some(val))
        } else {
            Ok(None)
        }
    }
}
