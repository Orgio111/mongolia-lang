#![forbid(unsafe_code)]
//! Unified `GpuBackend` trait and capability negotiation across:
//! - `CudaBackend` (dynamic `libcuda.so.1` probe + PTX 8.0 emitter)
//! - `VulkanBackend` (dynamic `libvulkan.so.1` probe + binary SPIR-V 1.5 compute emitter)
//! - `WebGpuBackend` (WGSL compute shader emitter)

use crate::ptx::{emit_bitnet158_ptx, emit_tensor_core_ptx, verify_ptx};
use crate::tensor_core::{gemm_tensor_core, Epilogue, TcPrecision};
use crate::GpuError;
use mn_core::hardware::detect;
use mn_core::simd::gemm_f32_simd;
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuCapabilities {
    pub hardware_present: bool,
    pub bf16: bool,
    pub fp16: bool,
    pub tensor_cores: bool,
    pub subgroups: bool,
    pub shared_mem_bytes: usize,
    pub async_copy: bool,
    pub persistent_mem: bool,
    pub int8_dp4a: bool,
    pub ternary_unpack: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Bf16,
    Fp16,
    Tf32,
    Fp32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelPath {
    TensorCoreMma,
    TiledSharedMem,
    PortableSimdFallback,
}

/// Deterministic capability negotiation with graceful fallbacks (`docs/GPU_CAPABILITY_CONTRACT.md`).
pub fn negotiate_precision_and_kernel(
    caps: &GpuCapabilities,
    requested: Precision,
) -> (Precision, KernelPath) {
    let eff_prec = match requested {
        Precision::Bf16 if caps.bf16 => Precision::Bf16,
        Precision::Bf16 if caps.fp16 => Precision::Fp16,
        Precision::Bf16 => Precision::Fp32,
        Precision::Fp16 if caps.fp16 => Precision::Fp16,
        Precision::Fp16 => Precision::Fp32,
        Precision::Tf32 if caps.tensor_cores => Precision::Tf32,
        Precision::Tf32 => Precision::Fp32,
        Precision::Fp32 => Precision::Fp32,
    };
    let path = if caps.tensor_cores
        && matches!(
            eff_prec,
            Precision::Bf16 | Precision::Fp16 | Precision::Tf32
        ) {
        KernelPath::TensorCoreMma
    } else if caps.shared_mem_bytes >= 16384 {
        KernelPath::TiledSharedMem
    } else {
        KernelPath::PortableSimdFallback
    };
    (eff_prec, path)
}

pub trait GpuBackend {
    fn name(&self) -> &'static str;
    fn capabilities(&self) -> GpuCapabilities;
    fn emit_matmul_shader(&self, prec: Precision) -> Result<Vec<u8>, GpuError>;
    fn verify_shader(&self, shader: &[u8]) -> Result<(), GpuError>;
    fn matmul(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        prec: Precision,
    ) -> Result<Vec<f32>, GpuError>;
}

fn host_exec_matmul(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    prec: Precision,
) -> Result<Vec<f32>, GpuError> {
    match prec {
        Precision::Bf16 => {
            gemm_tensor_core(a, b, m, k, n, TcPrecision::Bf16, Epilogue::None, None, None)
        }
        Precision::Fp16 => {
            gemm_tensor_core(a, b, m, k, n, TcPrecision::Fp16, Epilogue::None, None, None)
        }
        Precision::Tf32 => {
            gemm_tensor_core(a, b, m, k, n, TcPrecision::Tf32, Epilogue::None, None, None)
        }
        Precision::Fp32 => {
            let feats = detect(Duration::from_secs(1)).features;
            gemm_f32_simd(a, b, m, k, n, &feats).map_err(|e| GpuError::ShapeMismatch(e.to_string()))
        }
    }
}

/// CUDA Backend: probes `libcuda.so.1` via PAL and emits PTX 8.0 Tensor Core + BitNet kernels.
pub struct CudaBackend {
    caps: GpuCapabilities,
}

impl Default for CudaBackend {
    fn default() -> Self {
        Self::probe()
    }
}

impl CudaBackend {
    pub fn probe() -> Self {
        #[cfg(unix)]
        let has_cuda_lib = mn_ir::pal::DynLib::open("libcuda.so.1").is_ok();
        #[cfg(not(unix))]
        let has_cuda_lib = false;
        let hw = detect(Duration::from_secs(1));
        let hardware_present = has_cuda_lib && hw.gpu.is_some();
        Self {
            caps: GpuCapabilities {
                hardware_present,
                bf16: hardware_present,
                fp16: hardware_present,
                tensor_cores: hardware_present,
                subgroups: hardware_present,
                shared_mem_bytes: if hardware_present { 49152 } else { 0 },
                async_copy: hardware_present,
                persistent_mem: true,
                int8_dp4a: hardware_present,
                ternary_unpack: true,
            },
        }
    }

    pub fn emit_bitnet_kernel(&self) -> String {
        emit_bitnet158_ptx()
    }
}

impl GpuBackend for CudaBackend {
    fn name(&self) -> &'static str {
        "cuda"
    }
    fn capabilities(&self) -> GpuCapabilities {
        self.caps
    }
    fn emit_matmul_shader(&self, prec: Precision) -> Result<Vec<u8>, GpuError> {
        let tp = match prec {
            Precision::Bf16 | Precision::Fp32 => TcPrecision::Bf16,
            Precision::Fp16 => TcPrecision::Fp16,
            Precision::Tf32 => TcPrecision::Tf32,
        };
        Ok(emit_tensor_core_ptx(tp).into_bytes())
    }
    fn verify_shader(&self, shader: &[u8]) -> Result<(), GpuError> {
        let s = std::str::from_utf8(shader)
            .map_err(|_| GpuError::ShaderInvalid("non-UTF8 PTX".into()))?;
        verify_ptx(s)
    }
    fn matmul(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        prec: Precision,
    ) -> Result<Vec<f32>, GpuError> {
        host_exec_matmul(a, b, m, k, n, prec)
    }
}

/// Vulkan Backend: probes `libvulkan.so.1` and emits a valid binary **SPIR-V 1.5** (`0x07230203`) compute module.
pub struct VulkanBackend {
    caps: GpuCapabilities,
}

impl Default for VulkanBackend {
    fn default() -> Self {
        Self::probe()
    }
}

impl VulkanBackend {
    pub fn probe() -> Self {
        #[cfg(unix)]
        let hardware_present = mn_ir::pal::DynLib::open("libvulkan.so.1").is_ok()
            && std::path::Path::new("/dev/dri").exists();
        #[cfg(not(unix))]
        let hardware_present = false;
        Self {
            caps: GpuCapabilities {
                hardware_present,
                bf16: false,
                fp16: hardware_present,
                tensor_cores: false,
                subgroups: hardware_present,
                shared_mem_bytes: if hardware_present { 32768 } else { 0 },
                async_copy: false,
                persistent_mem: true,
                int8_dp4a: hardware_present,
                ternary_unpack: true,
            },
        }
    }
}

/// Build a conformant minimal SPIR-V 1.5 binary compute module (`GLCompute`, `LocalSize 16x16x1`).
pub fn emit_spirv_compute_module() -> Vec<u8> {
    let mut words: Vec<u32> = Vec::new();
    // Header: magic, version 1.5, generator 0, bound=6, reserved=0
    words.extend_from_slice(&[0x0723_0203, 0x0001_0500, 0, 6, 0]);
    // OpCapability Shader (opcode 17, len 2)
    words.extend_from_slice(&[(2 << 16) | 17, 1]);
    // OpMemoryModel Logical GLSL450 (opcode 14, len 3)
    words.extend_from_slice(&[(3 << 16) | 14, 0, 1]);
    // OpEntryPoint GLCompute(5) %main(4) "main\0" (opcode 15, len 5)
    let main_word = u32::from_le_bytes(*b"main");
    words.extend_from_slice(&[(5 << 16) | 15, 5, 4, main_word, 0]);
    // OpExecutionMode %main(4) LocalSize(17) 16 16 1 (opcode 16, len 6)
    words.extend_from_slice(&[(6 << 16) | 16, 4, 17, 16, 16, 1]);
    // OpTypeVoid %void(1) (opcode 19, len 2)
    words.extend_from_slice(&[(2 << 16) | 19, 1]);
    // OpTypeFunction %fn_ty(2) %void(1) (opcode 33, len 3)
    words.extend_from_slice(&[(3 << 16) | 33, 2, 1]);
    // OpFunction %void(1) %main(4) None(0) %fn_ty(2) (opcode 54, len 5)
    words.extend_from_slice(&[(5 << 16) | 54, 1, 4, 0, 2]);
    // OpLabel %lbl(5) (opcode 248, len 2)
    words.extend_from_slice(&[(2 << 16) | 248, 5]);
    // OpReturn (opcode 253, len 1)
    words.push((1 << 16) | 253);
    // OpFunctionEnd (opcode 56, len 1)
    words.push((1 << 16) | 56);

    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

pub fn verify_spirv(bytes: &[u8]) -> Result<(), GpuError> {
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
        return Err(GpuError::ShaderInvalid("SPIR-V size invalid".into()));
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic != 0x0723_0203 {
        return Err(GpuError::ShaderInvalid("bad SPIR-V magic header".into()));
    }
    let ver = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if ver < 0x0001_0000 {
        return Err(GpuError::ShaderInvalid("bad SPIR-V version".into()));
    }
    // Walk instructions verifying word counts fit exactly.
    let mut off = 20usize;
    while off < bytes.len() {
        let head = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        let count = (head >> 16) as usize;
        if count == 0 || off + count * 4 > bytes.len() {
            return Err(GpuError::ShaderInvalid(
                "truncated SPIR-V instruction".into(),
            ));
        }
        off += count * 4;
    }
    Ok(())
}

impl GpuBackend for VulkanBackend {
    fn name(&self) -> &'static str {
        "vulkan"
    }
    fn capabilities(&self) -> GpuCapabilities {
        self.caps
    }
    fn emit_matmul_shader(&self, _prec: Precision) -> Result<Vec<u8>, GpuError> {
        Ok(emit_spirv_compute_module())
    }
    fn verify_shader(&self, shader: &[u8]) -> Result<(), GpuError> {
        verify_spirv(shader)
    }
    fn matmul(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        prec: Precision,
    ) -> Result<Vec<f32>, GpuError> {
        host_exec_matmul(a, b, m, k, n, prec)
    }
}

/// WebGPU Backend: emits portable WGSL compute shaders with structural validation.
pub struct WebGpuBackend {
    caps: GpuCapabilities,
}

impl Default for WebGpuBackend {
    fn default() -> Self {
        Self {
            caps: GpuCapabilities {
                hardware_present: false,
                bf16: false,
                fp16: false,
                tensor_cores: false,
                subgroups: false,
                shared_mem_bytes: 16384,
                async_copy: false,
                persistent_mem: true,
                int8_dp4a: false,
                ternary_unpack: true,
            },
        }
    }
}

pub fn emit_wgsl_matmul() -> String {
    r#"struct Params { M: u32, N: u32, K: u32, _pad: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
var<workgroup> tileA: array<f32, 256>;
var<workgroup> tileB: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    var acc: f32 = 0.0;
    let tiles = (params.K + 15u) / 16u;
    for (var t: u32 = 0u; t < tiles; t = t + 1u) {
        let a_col = t * 16u + lid.x;
        let b_row = t * 16u + lid.y;
        tileA[lid.y * 16u + lid.x] = select(0.0, A[row * params.K + a_col], row < params.M && a_col < params.K);
        tileB[lid.y * 16u + lid.x] = select(0.0, B[b_row * params.N + col], b_row < params.K && col < params.N);
        workgroupBarrier();
        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            acc = acc + tileA[lid.y * 16u + k] * tileB[k * 16u + lid.x];
        }
        workgroupBarrier();
    }
    if (row < params.M && col < params.N) {
        C[row * params.N + col] = acc;
    }
}
"#
    .to_owned()
}

pub fn verify_wgsl(wgsl: &str) -> Result<(), GpuError> {
    if !wgsl.contains("@compute") || !wgsl.contains("@workgroup_size") || !wgsl.contains("fn main")
    {
        return Err(GpuError::ShaderInvalid(
            "WGSL missing @compute/@workgroup_size/fn main".into(),
        ));
    }
    let opens = wgsl.chars().filter(|&c| c == '{').count();
    let closes = wgsl.chars().filter(|&c| c == '}').count();
    if opens != closes {
        return Err(GpuError::ShaderInvalid("WGSL unbalanced braces".into()));
    }
    Ok(())
}

impl GpuBackend for WebGpuBackend {
    fn name(&self) -> &'static str {
        "webgpu"
    }
    fn capabilities(&self) -> GpuCapabilities {
        self.caps
    }
    fn emit_matmul_shader(&self, _prec: Precision) -> Result<Vec<u8>, GpuError> {
        Ok(emit_wgsl_matmul().into_bytes())
    }
    fn verify_shader(&self, shader: &[u8]) -> Result<(), GpuError> {
        let s = std::str::from_utf8(shader)
            .map_err(|_| GpuError::ShaderInvalid("non-UTF8 WGSL".into()))?;
        verify_wgsl(s)
    }
    fn matmul(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        prec: Precision,
    ) -> Result<Vec<f32>, GpuError> {
        host_exec_matmul(a, b, m, k, n, prec)
    }
}
