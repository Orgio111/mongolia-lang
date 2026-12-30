//! Unified GPU backend capability contract and `MNG3` persistent slab pool.
//! Pure safe Rust: works identically on CPU-only hosts and GPU-equipped hosts,
//! enforcing strict capability negotiation (never silent precision downgrades)
//! and zero per-step slab allocation churn during steady-state training/inference.

use std::collections::BTreeMap;

/// Runtime capability profile advertised by a compute backend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuCapabilities {
    pub backend: String,
    pub bf16: bool,
    pub fp16: bool,
    pub tensor_cores: bool,
    pub subgroups: bool,
    pub shared_mem_bytes: usize,
    pub async_copy: bool,
    pub persistent_pool: bool,
    pub int8_dp4a: bool,
    pub ternary_unpack: bool,
    pub vram_budget_bytes: u64,
}

impl GpuCapabilities {
    /// Honest capability descriptor for CPU-only hosts (zero fabricated GPU features).
    pub fn cpu_reference(ram_budget_bytes: u64) -> Self {
        Self {
            backend: "cpu-reference".into(),
            bf16: false,
            fp16: false,
            tensor_cores: false,
            subgroups: false,
            shared_mem_bytes: 0,
            async_copy: false,
            persistent_pool: true,
            int8_dp4a: false,
            ternary_unpack: true,
            vram_budget_bytes: ram_budget_bytes,
        }
    }
}

/// Feature and memory contract required before launching a kernel.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KernelRequirement {
    pub name: String,
    pub require_bf16: bool,
    pub require_fp16: bool,
    pub require_tensor_cores: bool,
    pub require_subgroups: bool,
    pub min_shared_mem_bytes: usize,
    pub require_async_copy: bool,
    pub require_persistent_pool: bool,
    pub require_int8_dp4a: bool,
    pub require_ternary_unpack: bool,
    pub required_vram_bytes: u64,
    pub allow_cpu_fallback: bool,
}

/// Result of strict capability negotiation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CapabilityVerdict {
    Accepted,
    CpuFallback {
        reason: String,
    },
    Rejected {
        code: &'static str,
        reasons: Vec<String>,
    },
}

/// Strictly negotiate kernel requirements against backend capabilities.
/// Missing features never silently downgrade precision.
pub fn negotiate(caps: &GpuCapabilities, req: &KernelRequirement) -> CapabilityVerdict {
    let mut missing = Vec::new();
    if req.require_bf16 && !caps.bf16 {
        missing.push("bf16".into());
    }
    if req.require_fp16 && !caps.fp16 {
        missing.push("fp16".into());
    }
    if req.require_tensor_cores && !caps.tensor_cores {
        missing.push("tensor_cores".into());
    }
    if req.require_subgroups && !caps.subgroups {
        missing.push("subgroups".into());
    }
    if req.min_shared_mem_bytes > caps.shared_mem_bytes {
        missing.push(format!(
            "shared_mem_bytes ({} < {})",
            caps.shared_mem_bytes, req.min_shared_mem_bytes
        ));
    }
    if req.require_async_copy && !caps.async_copy {
        missing.push("async_copy".into());
    }
    if req.require_persistent_pool && !caps.persistent_pool {
        missing.push("persistent_pool".into());
    }
    if req.require_int8_dp4a && !caps.int8_dp4a {
        missing.push("int8_dp4a".into());
    }
    if req.require_ternary_unpack && !caps.ternary_unpack {
        missing.push("ternary_unpack".into());
    }
    if req.required_vram_bytes > caps.vram_budget_bytes {
        missing.push(format!(
            "vram_budget_bytes ({} < {})",
            caps.vram_budget_bytes, req.required_vram_bytes
        ));
    }
    if missing.is_empty() {
        CapabilityVerdict::Accepted
    } else if req.allow_cpu_fallback && !req.require_bf16 && !req.require_fp16 {
        CapabilityVerdict::CpuFallback {
            reason: format!(
                "backend `{}` missing [{}]; using CPU reference",
                caps.backend,
                missing.join(", ")
            ),
        }
    } else {
        CapabilityVerdict::Rejected {
            code: "E_GPU_CAP",
            reasons: missing,
        }
    }
}

/// Hardware-neutral backend trait shared by CUDA, WebGPU, Vulkan, OpenVINO, and CPU reference.
pub trait GpuBackend {
    fn capabilities(&self) -> &GpuCapabilities;
    fn negotiate(&self, req: &KernelRequirement) -> CapabilityVerdict {
        negotiate(self.capabilities(), req)
    }
    fn emit_shader(&self, kind: super::gpu_emitters::GpuKernelKind) -> String;
    fn execute_matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>, String>;
}

/// Always-available safe CPU reference backend using `crate::simd` runtime dispatch.
pub struct CpuReferenceBackend {
    caps: GpuCapabilities,
}

impl CpuReferenceBackend {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            caps: GpuCapabilities::cpu_reference(budget_bytes),
        }
    }
}

impl GpuBackend for CpuReferenceBackend {
    fn capabilities(&self) -> &GpuCapabilities {
        &self.caps
    }
    fn emit_shader(&self, kind: super::gpu_emitters::GpuKernelKind) -> String {
        super::gpu_emitters::emit_wgsl(kind)
    }
    fn execute_matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>, String> {
        let hw = crate::hardware::detect(std::time::Duration::from_secs(1));
        crate::simd::gemm_f32(a, b, m, k, n, &hw.features).map_err(|e| e.to_string())
    }
}

// ---------------------------------------------------------------------------
// MNG3 Persistent Slab Pool (Zero-Realloc Steady-State Allocator)
// ---------------------------------------------------------------------------

pub const SLAB_ALIGNMENT: u64 = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlabHandle {
    pub id: u64,
    pub class_bytes: u64,
    pub device_id: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuAllocError {
    ZeroSize,
    OutOfVram {
        requested: u64,
        used: u64,
        budget: u64,
    },
    InvalidHandle(u64),
    DoubleFree(u64),
    CrossDeviceMisuse {
        expected: u32,
        actual: u32,
    },
    StreamError(&'static str),
    Cancelled,
    ArithmeticOverflow,
}

impl std::fmt::Display for GpuAllocError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroSize => write!(f, "E_GPU_ALLOC: allocation size must be > 0"),
            Self::OutOfVram {
                requested,
                used,
                budget,
            } => write!(
                f,
                "E_GPU_OOM: requested {requested} bytes with {used}/{budget} bytes reserved"
            ),
            Self::InvalidHandle(id) => write!(f, "E_GPU_ALLOC: unknown slab handle {id}"),
            Self::DoubleFree(id) => write!(f, "E_GPU_ALLOC: double free of slab handle {id}"),
            Self::CrossDeviceMisuse { expected, actual } => write!(
                f,
                "E_GPU_DEVICE: handle from device {actual} used on device {expected}"
            ),
            Self::StreamError(msg) => write!(f, "E_GPU_STREAM: {msg}"),
            Self::Cancelled => write!(f, "E_CANCELLED: GPU operation cancelled"),
            Self::ArithmeticOverflow => write!(f, "E_GPU_ALLOC: size arithmetic overflow"),
        }
    }
}

impl std::error::Error for GpuAllocError {}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub active_bytes: u64,
    pub pooled_bytes: u64,
    pub reserved_bytes: u64,
    pub high_watermark_bytes: u64,
    pub total_slab_allocations: u64,
    pub reused_allocations: u64,
    pub evicted_slabs: u64,
    pub step_index: u64,
    pub step_new_slab_allocations: u64,
}

fn round_slab_class(bytes: u64) -> Result<u64, GpuAllocError> {
    if bytes == 0 {
        return Err(GpuAllocError::ZeroSize);
    }
    let aligned = bytes
        .checked_add(SLAB_ALIGNMENT - 1)
        .ok_or(GpuAllocError::ArithmeticOverflow)?
        & !(SLAB_ALIGNMENT - 1);
    aligned
        .checked_next_power_of_two()
        .ok_or(GpuAllocError::ArithmeticOverflow)
}

/// Persistent power-of-two slab pool modeling `MNG3` zero-realloc step reuse.
pub struct Mng3SlabPool {
    device_id: u32,
    budget_bytes: u64,
    next_id: u64,
    free_lists: BTreeMap<u64, Vec<u64>>,
    active: BTreeMap<u64, u64>,
    stats: PoolStats,
}

impl Mng3SlabPool {
    pub fn new(budget_bytes: u64) -> Self {
        Self::new_on_device(0, budget_bytes)
    }

    pub fn new_on_device(device_id: u32, budget_bytes: u64) -> Self {
        Self {
            device_id,
            budget_bytes,
            next_id: 1,
            free_lists: BTreeMap::new(),
            active: BTreeMap::new(),
            stats: PoolStats::default(),
        }
    }

    pub fn device_id(&self) -> u32 {
        self.device_id
    }

    pub fn stats(&self) -> PoolStats {
        self.stats
    }

    pub fn begin_step(&mut self) {
        self.stats.step_index = self.stats.step_index.saturating_add(1);
        self.stats.step_new_slab_allocations = 0;
    }

    pub fn end_step(&mut self) -> PoolStats {
        self.stats
    }

    pub fn alloc(&mut self, bytes: u64) -> Result<SlabHandle, GpuAllocError> {
        let class_bytes = round_slab_class(bytes)?;
        if let Some(list) = self.free_lists.get_mut(&class_bytes) {
            if let Some(id) = list.pop() {
                self.stats.pooled_bytes = self.stats.pooled_bytes.saturating_sub(class_bytes);
                self.stats.active_bytes = self.stats.active_bytes.saturating_add(class_bytes);
                self.stats.reused_allocations = self.stats.reused_allocations.saturating_add(1);
                self.stats.high_watermark_bytes =
                    self.stats.high_watermark_bytes.max(self.stats.active_bytes);
                self.active.insert(id, class_bytes);
                return Ok(SlabHandle {
                    id,
                    class_bytes,
                    device_id: self.device_id,
                });
            }
        }
        // Evict idle slabs under VRAM pressure before refusing allocation.
        while self
            .stats
            .reserved_bytes
            .checked_add(class_bytes)
            .is_none_or(|n| n > self.budget_bytes)
        {
            let victim_class = self
                .free_lists
                .iter()
                .rev()
                .find(|(_, v)| !v.is_empty())
                .map(|(k, _)| *k);
            let Some(vc) = victim_class else {
                return Err(GpuAllocError::OutOfVram {
                    requested: class_bytes,
                    used: self.stats.reserved_bytes,
                    budget: self.budget_bytes,
                });
            };
            if let Some(v) = self.free_lists.get_mut(&vc) {
                if v.pop().is_some() {
                    self.stats.pooled_bytes = self.stats.pooled_bytes.saturating_sub(vc);
                    self.stats.reserved_bytes = self.stats.reserved_bytes.saturating_sub(vc);
                    self.stats.evicted_slabs = self.stats.evicted_slabs.saturating_add(1);
                }
            }
        }
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or(GpuAllocError::ArithmeticOverflow)?;
        self.active.insert(id, class_bytes);
        self.stats.active_bytes = self.stats.active_bytes.saturating_add(class_bytes);
        self.stats.reserved_bytes = self.stats.reserved_bytes.saturating_add(class_bytes);
        self.stats.total_slab_allocations = self.stats.total_slab_allocations.saturating_add(1);
        self.stats.step_new_slab_allocations =
            self.stats.step_new_slab_allocations.saturating_add(1);
        self.stats.high_watermark_bytes =
            self.stats.high_watermark_bytes.max(self.stats.active_bytes);
        Ok(SlabHandle {
            id,
            class_bytes,
            device_id: self.device_id,
        })
    }

    pub fn release(&mut self, handle: SlabHandle) -> Result<(), GpuAllocError> {
        if handle.device_id != self.device_id {
            return Err(GpuAllocError::CrossDeviceMisuse {
                expected: self.device_id,
                actual: handle.device_id,
            });
        }
        let Some(class_bytes) = self.active.remove(&handle.id) else {
            if self
                .free_lists
                .values()
                .any(|list| list.contains(&handle.id))
            {
                return Err(GpuAllocError::DoubleFree(handle.id));
            }
            return Err(GpuAllocError::InvalidHandle(handle.id));
        };
        if class_bytes != handle.class_bytes {
            return Err(GpuAllocError::InvalidHandle(handle.id));
        }
        self.stats.active_bytes = self.stats.active_bytes.saturating_sub(class_bytes);
        self.stats.pooled_bytes = self.stats.pooled_bytes.saturating_add(class_bytes);
        self.free_lists
            .entry(class_bytes)
            .or_default()
            .push(handle.id);
        Ok(())
    }
}

/// RAII device buffer wrapper guaranteeing slab release on normal return, error, or panic (VXN-076).
pub struct ScopedDeviceBuffer {
    pool: std::sync::Arc<std::sync::Mutex<Mng3SlabPool>>,
    handle: Option<SlabHandle>,
    stream_id: u64,
}

impl ScopedDeviceBuffer {
    pub fn alloc(
        pool: std::sync::Arc<std::sync::Mutex<Mng3SlabPool>>,
        bytes: u64,
        stream_id: u64,
    ) -> Result<Self, GpuAllocError> {
        let handle = pool
            .lock()
            .map_err(|_| GpuAllocError::StreamError("pool mutex poisoned"))?
            .alloc(bytes)?;
        Ok(Self {
            pool,
            handle: Some(handle),
            stream_id,
        })
    }

    pub fn handle(&self) -> Option<SlabHandle> {
        self.handle
    }

    pub fn stream_id(&self) -> u64 {
        self.stream_id
    }
}

impl Drop for ScopedDeviceBuffer {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            if let Ok(mut p) = self.pool.lock() {
                let _ = p.release(h);
            }
        }
    }
}

/// Device-scoped execution stream tracking sequence ordering and lifetime.
#[derive(Clone, Debug)]
pub struct GpuStream {
    pub id: u64,
    pub device_id: u32,
    next_seq: u64,
    destroyed: bool,
}

/// Device-scoped synchronization event recorded on a `GpuStream`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuEvent {
    pub stream_id: u64,
    pub device_id: u32,
    pub seq: u64,
    recorded: bool,
}

impl GpuStream {
    pub fn new(id: u64, device_id: u32) -> Self {
        Self {
            id,
            device_id,
            next_seq: 1,
            destroyed: false,
        }
    }

    pub fn record(&mut self) -> Result<GpuEvent, GpuAllocError> {
        if self.destroyed {
            return Err(GpuAllocError::StreamError("stream already destroyed"));
        }
        let seq = self.next_seq;
        self.next_seq = self
            .next_seq
            .checked_add(1)
            .ok_or(GpuAllocError::ArithmeticOverflow)?;
        Ok(GpuEvent {
            stream_id: self.id,
            device_id: self.device_id,
            seq,
            recorded: true,
        })
    }

    pub fn wait_event(&self, ev: GpuEvent) -> Result<(), GpuAllocError> {
        if self.destroyed {
            return Err(GpuAllocError::StreamError("stream already destroyed"));
        }
        if ev.device_id != self.device_id {
            return Err(GpuAllocError::CrossDeviceMisuse {
                expected: self.device_id,
                actual: ev.device_id,
            });
        }
        if !ev.recorded {
            return Err(GpuAllocError::StreamError(
                "cannot wait on unrecorded event",
            ));
        }
        Ok(())
    }

    pub fn destroy(&mut self) {
        self.destroyed = true;
    }
}

/// Host-verified dynamic-rank resident tensor supporting chained multi-op execution over `Mng3SlabPool`.
pub struct ResidentTensorDyn {
    pub shape: Vec<usize>,
    pub buffer: ScopedDeviceBuffer,
    data: Vec<f64>,
}

impl ResidentTensorDyn {
    pub fn from_host(
        pool: std::sync::Arc<std::sync::Mutex<Mng3SlabPool>>,
        shape: Vec<usize>,
        data: Vec<f64>,
        stream_id: u64,
    ) -> Result<Self, GpuAllocError> {
        if shape.is_empty() || shape.contains(&0) {
            return Err(GpuAllocError::ZeroSize);
        }
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or(GpuAllocError::ArithmeticOverflow)?;
        if numel != data.len() {
            return Err(GpuAllocError::StreamError("shape/data length mismatch"));
        }
        let bytes = (numel as u64)
            .checked_mul(8)
            .ok_or(GpuAllocError::ArithmeticOverflow)?;
        let buffer = ScopedDeviceBuffer::alloc(pool, bytes, stream_id)?;
        Ok(Self {
            shape,
            buffer,
            data,
        })
    }

    pub fn add_checked(
        &self,
        other: &Self,
        pool: std::sync::Arc<std::sync::Mutex<Mng3SlabPool>>,
        stream_id: u64,
        cancel: Option<&crate::engine::values::CancelToken>,
    ) -> Result<Self, GpuAllocError> {
        if let Some(tok) = cancel {
            if tok.check(&crate::frontend::Span::default()).is_err() {
                return Err(GpuAllocError::Cancelled);
            }
        }
        if self.shape != other.shape {
            return Err(GpuAllocError::StreamError("tensor shape mismatch"));
        }
        let (Some(lh), Some(rh)) = (self.buffer.handle(), other.buffer.handle()) else {
            return Err(GpuAllocError::InvalidHandle(0));
        };
        if lh.device_id != rh.device_id {
            return Err(GpuAllocError::CrossDeviceMisuse {
                expected: lh.device_id,
                actual: rh.device_id,
            });
        }
        let out: Vec<f64> = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| a + b)
            .collect();
        Self::from_host(pool, self.shape.clone(), out, stream_id)
    }

    pub fn to_host(&self) -> &[f64] {
        &self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capability_negotiation_never_silently_downgrades_precision() {
        let cpu = GpuCapabilities::cpu_reference(16 * 1024 * 1024);
        let req_bf16 = KernelRequirement {
            name: "gemm_bf16".into(),
            require_bf16: true,
            allow_cpu_fallback: true,
            ..Default::default()
        };
        match negotiate(&cpu, &req_bf16) {
            CapabilityVerdict::Rejected { code, reasons } => {
                assert_eq!(code, "E_GPU_CAP");
                assert!(reasons.iter().any(|r| r.contains("bf16")));
            }
            other => panic!("expected rejection, got {other:?}"),
        }

        let req_tc = KernelRequirement {
            name: "matmul_fp32".into(),
            require_tensor_cores: true,
            allow_cpu_fallback: true,
            ..Default::default()
        };
        assert!(matches!(
            negotiate(&cpu, &req_tc),
            CapabilityVerdict::CpuFallback { .. }
        ));

        let req_ternary = KernelRequirement {
            name: "bitnet_158".into(),
            require_ternary_unpack: true,
            require_persistent_pool: true,
            required_vram_bytes: 1024,
            ..Default::default()
        };
        assert_eq!(negotiate(&cpu, &req_ternary), CapabilityVerdict::Accepted);
    }

    #[test]
    fn mng3_slab_pool_has_zero_churn_across_steps_and_enforces_oom() {
        let mut pool = Mng3SlabPool::new(4096);
        for step in 1..=100 {
            pool.begin_step();
            let a = pool.alloc(500).unwrap();
            let b = pool.alloc(1000).unwrap();
            assert_eq!(a.class_bytes, 512);
            assert_eq!(b.class_bytes, 1024);
            pool.release(a).unwrap();
            pool.release(b).unwrap();
            let s = pool.end_step();
            if step == 1 {
                assert_eq!(s.step_new_slab_allocations, 2);
            } else {
                assert_eq!(
                    s.step_new_slab_allocations, 0,
                    "step {step} allocated a new slab instead of reusing pool"
                );
            }
        }
        let stats = pool.stats();
        assert_eq!(stats.total_slab_allocations, 2);
        assert_eq!(stats.reused_allocations, 198);
        assert_eq!(stats.active_bytes, 0);
        assert_eq!(stats.pooled_bytes, 1536);
        assert_eq!(stats.high_watermark_bytes, 1536);

        // Idle eviction frees pooled 512 + 1024 slabs to satisfy a 4096-byte allocation.
        let big = pool.alloc(4096).unwrap();
        assert_eq!(pool.stats().evicted_slabs, 2);
        assert!(matches!(
            pool.alloc(256),
            Err(GpuAllocError::OutOfVram { .. })
        ));
        pool.release(big).unwrap();
        assert!(matches!(
            pool.release(big),
            Err(GpuAllocError::DoubleFree(_))
        ));
    }
}
