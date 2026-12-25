#![forbid(unsafe_code)]
//! Persistent stream-ordered GPU slab memory pool, pinned host staging ring,
//! VRAM high-watermark tracking, and strict OOM guard.

use crate::GpuError;
use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceBufferHandle {
    pub id: u64,
    pub stream: u32,
    pub size_bytes: usize,
    pub slab_bytes: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolTelemetry {
    pub live_bytes: usize,
    pub reserved_bytes: usize,
    pub high_watermark_bytes: usize,
    pub total_allocs: u64,
    pub slab_reuses: u64,
    pub oom_events: u64,
}

struct Slab {
    stream: u32,
    data: Vec<f32>,
    size_bytes: usize,
    slab_bytes: usize,
    in_use: bool,
}

/// Pinned host-side staging buffer ring for async H2D/D2H transfers.
pub struct PinnedHostBuffer {
    slots: VecDeque<Vec<f32>>,
    pub capacity_bytes: usize,
}

impl PinnedHostBuffer {
    pub fn new(slots: usize, floats_per_slot: usize) -> Self {
        let mut q = VecDeque::with_capacity(slots);
        for _ in 0..slots {
            q.push_back(vec![0.0f32; floats_per_slot]);
        }
        Self {
            slots: q,
            capacity_bytes: slots.saturating_mul(floats_per_slot).saturating_mul(4),
        }
    }

    pub fn stage(&mut self, src: &[f32]) -> Result<Vec<f32>, GpuError> {
        let mut buf = self
            .slots
            .pop_front()
            .unwrap_or_else(|| vec![0.0f32; src.len()]);
        if buf.len() < src.len() {
            buf.resize(src.len(), 0.0);
        }
        buf[..src.len()].copy_from_slice(src);
        let out = buf[..src.len()].to_vec();
        self.slots.push_back(buf);
        Ok(out)
    }
}

/// Caching slab arena guaranteeing zero reallocation churn across steady-state training steps.
pub struct DeviceMemoryPool {
    next_id: u64,
    vram_limit_bytes: usize,
    slabs: BTreeMap<u64, Slab>,
    free_lists: BTreeMap<(u32, usize), Vec<u64>>,
    telemetry: PoolTelemetry,
}

fn round_slab(bytes: usize) -> usize {
    let min = 256usize;
    bytes.max(min).next_power_of_two()
}

impl DeviceMemoryPool {
    pub fn new(vram_limit_bytes: usize) -> Self {
        Self {
            next_id: 1,
            vram_limit_bytes,
            slabs: BTreeMap::new(),
            free_lists: BTreeMap::new(),
            telemetry: PoolTelemetry::default(),
        }
    }

    pub fn telemetry(&self) -> PoolTelemetry {
        self.telemetry
    }

    pub fn alloc_on_stream(
        &mut self,
        bytes: usize,
        stream: u32,
    ) -> Result<DeviceBufferHandle, GpuError> {
        let slab_bytes = round_slab(bytes);
        if let Some(list) = self.free_lists.get_mut(&(stream, slab_bytes)) {
            if let Some(id) = list.pop() {
                let slab = self.slabs.get_mut(&id).ok_or(GpuError::InvalidBuffer(id))?;
                slab.in_use = true;
                slab.size_bytes = bytes;
                self.telemetry.live_bytes = self.telemetry.live_bytes.saturating_add(slab_bytes);
                self.telemetry.high_watermark_bytes = self
                    .telemetry
                    .high_watermark_bytes
                    .max(self.telemetry.live_bytes);
                self.telemetry.slab_reuses += 1;
                return Ok(DeviceBufferHandle {
                    id,
                    stream,
                    size_bytes: bytes,
                    slab_bytes,
                });
            }
        }
        let next_reserved = self
            .telemetry
            .reserved_bytes
            .checked_add(slab_bytes)
            .ok_or(GpuError::OutOfMemory {
                requested: slab_bytes,
                live: self.telemetry.live_bytes,
                limit: self.vram_limit_bytes,
            })?;
        if next_reserved > self.vram_limit_bytes {
            self.telemetry.oom_events += 1;
            return Err(GpuError::OutOfMemory {
                requested: slab_bytes,
                live: self.telemetry.live_bytes,
                limit: self.vram_limit_bytes,
            });
        }
        let id = self.next_id;
        self.next_id += 1;
        let floats = slab_bytes.div_ceil(4);
        self.slabs.insert(
            id,
            Slab {
                stream,
                data: vec![0.0f32; floats],
                size_bytes: bytes,
                slab_bytes,
                in_use: true,
            },
        );
        self.telemetry.reserved_bytes = next_reserved;
        self.telemetry.live_bytes = self.telemetry.live_bytes.saturating_add(slab_bytes);
        self.telemetry.high_watermark_bytes = self
            .telemetry
            .high_watermark_bytes
            .max(self.telemetry.live_bytes);
        self.telemetry.total_allocs += 1;
        Ok(DeviceBufferHandle {
            id,
            stream,
            size_bytes: bytes,
            slab_bytes,
        })
    }

    pub fn free_on_stream(&mut self, handle: DeviceBufferHandle) -> Result<(), GpuError> {
        let slab = self
            .slabs
            .get_mut(&handle.id)
            .ok_or(GpuError::InvalidBuffer(handle.id))?;
        if !slab.in_use || slab.stream != handle.stream {
            return Err(GpuError::InvalidBuffer(handle.id));
        }
        slab.in_use = false;
        self.telemetry.live_bytes = self.telemetry.live_bytes.saturating_sub(slab.slab_bytes);
        self.free_lists
            .entry((slab.stream, slab.slab_bytes))
            .or_default()
            .push(handle.id);
        Ok(())
    }

    pub fn read_f32(&self, handle: DeviceBufferHandle) -> Result<&[f32], GpuError> {
        let slab = self
            .slabs
            .get(&handle.id)
            .ok_or(GpuError::InvalidBuffer(handle.id))?;
        if !slab.in_use {
            return Err(GpuError::InvalidBuffer(handle.id));
        }
        Ok(&slab.data[..handle.size_bytes / 4])
    }

    pub fn write_f32(&mut self, handle: DeviceBufferHandle, src: &[f32]) -> Result<(), GpuError> {
        let slab = self
            .slabs
            .get_mut(&handle.id)
            .ok_or(GpuError::InvalidBuffer(handle.id))?;
        if !slab.in_use || src.len() * 4 > slab.slab_bytes {
            return Err(GpuError::InvalidBuffer(handle.id));
        }
        slab.data[..src.len()].copy_from_slice(src);
        Ok(())
    }

    pub fn read_f32_mut(&mut self, handle: DeviceBufferHandle) -> Result<&mut [f32], GpuError> {
        let slab = self
            .slabs
            .get_mut(&handle.id)
            .ok_or(GpuError::InvalidBuffer(handle.id))?;
        if !slab.in_use {
            return Err(GpuError::InvalidBuffer(handle.id));
        }
        Ok(&mut slab.data[..handle.size_bytes / 4])
    }
}
