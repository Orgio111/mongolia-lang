#![forbid(unsafe_code)]
//! Mongolia v1.0 GPU compute, persistent memory management, Tensor Core kernels,
//! backward passes, fused AdamW, unified CUDA/Vulkan/WebGPU capability contract,
//! and nanosecond event profiling.

pub mod alloc;
pub mod backend;
pub mod backward;
pub mod optim;
pub mod profiler;
pub mod ptx;
pub mod resident;
pub mod tensor_core;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuError {
    OutOfMemory {
        requested: usize,
        live: usize,
        limit: usize,
    },
    InvalidBuffer(u64),
    ShapeMismatch(String),
    BackendUnavailable(String),
    ShaderInvalid(String),
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutOfMemory {
                requested,
                live,
                limit,
            } => {
                write!(
                    f,
                    "VRAM OOM: requested {requested}B, live {live}B, limit {limit}B"
                )
            }
            Self::InvalidBuffer(id) => write!(f, "invalid or freed device buffer #{id}"),
            Self::ShapeMismatch(s) => write!(f, "shape mismatch: {s}"),
            Self::BackendUnavailable(s) => write!(f, "backend unavailable: {s}"),
            Self::ShaderInvalid(s) => write!(f, "invalid shader module: {s}"),
        }
    }
}

impl std::error::Error for GpuError {}

pub use alloc::{DeviceBufferHandle, DeviceMemoryPool, PinnedHostBuffer, PoolTelemetry};
pub use backend::{
    negotiate_precision_and_kernel, CudaBackend, GpuBackend, GpuCapabilities, KernelPath,
    Precision, VulkanBackend, WebGpuBackend,
};
pub use resident::{GpuResidentTrainer, TransferStats};
pub use tensor_core::{gemm_tensor_core, Epilogue, TcPrecision};
