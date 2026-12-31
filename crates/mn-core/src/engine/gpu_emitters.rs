//! Full WGSL compute shader and CUDA C++ kernel emitters for CPU-safe validation
//! covering elementwise (`add`, `mul`, `silu`, `gelu`), tiled shared-memory matmul,
//! workgroup-reduction `RMSNorm`, numerically stable `Softmax`, and `BitNet 1.58b`.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuKernelKind {
    ElementwiseAdd,
    ElementwiseMul,
    ElementwiseSilu,
    ElementwiseGelu,
    MatmulTiled,
    RmsNorm,
    Softmax,
    BitNetTernary,
}

pub const ALL_GPU_KERNELS: &[GpuKernelKind] = &[
    GpuKernelKind::ElementwiseAdd,
    GpuKernelKind::ElementwiseMul,
    GpuKernelKind::ElementwiseSilu,
    GpuKernelKind::ElementwiseGelu,
    GpuKernelKind::MatmulTiled,
    GpuKernelKind::RmsNorm,
    GpuKernelKind::Softmax,
    GpuKernelKind::BitNetTernary,
];

impl GpuKernelKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::ElementwiseAdd => "elementwise_add",
            Self::ElementwiseMul => "elementwise_mul",
            Self::ElementwiseSilu => "elementwise_silu",
            Self::ElementwiseGelu => "elementwise_gelu",
            Self::MatmulTiled => "matmul_tiled",
            Self::RmsNorm => "rmsnorm",
            Self::Softmax => "softmax",
            Self::BitNetTernary => "bitnet_ternary",
        }
    }
}

/// Emit valid WGSL compute shader source for the given kernel family.
pub fn emit_wgsl(kind: GpuKernelKind) -> String {
    match kind {
        GpuKernelKind::ElementwiseAdd => r#"@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@compute @workgroup_size(64)
fn elementwise_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < arrayLength(&out_buf)) { out_buf[i] = a[i] + b[i]; }
}
"#
        .into(),
        GpuKernelKind::ElementwiseMul => r#"@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@compute @workgroup_size(64)
fn elementwise_mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < arrayLength(&out_buf)) { out_buf[i] = a[i] * b[i]; }
}
"#
        .into(),
        GpuKernelKind::ElementwiseSilu => r#"@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<f32>;
@compute @workgroup_size(64)
fn elementwise_silu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < arrayLength(&out_buf)) {
        let v = x[i];
        out_buf[i] = v / (1.0 + exp(-v));
    }
}
"#
        .into(),
        GpuKernelKind::ElementwiseGelu => r#"@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<f32>;
@compute @workgroup_size(64)
fn elementwise_gelu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < arrayLength(&out_buf)) {
        let v = x[i];
        let c = 0.7978845608 * (v + 0.044715 * v * v * v);
        out_buf[i] = 0.5 * v * (1.0 + tanh(c));
    }
}
"#
        .into(),
        GpuKernelKind::MatmulTiled => r#"struct Dims { m: u32, n: u32, k: u32, _pad: u32, };
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dims;
var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;
@compute @workgroup_size(16, 16, 1)
fn matmul_tiled(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    var acc: f32 = 0.0;
    let tiles = (dims.k + 15u) / 16u;
    for (var t: u32 = 0u; t < tiles; t = t + 1u) {
        let a_col = t * 16u + lid.x;
        let b_row = t * 16u + lid.y;
        tile_a[lid.y * 16u + lid.x] = select(0.0, a[row * dims.k + a_col], row < dims.m && a_col < dims.k);
        tile_b[lid.y * 16u + lid.x] = select(0.0, b[b_row * dims.n + col], b_row < dims.k && col < dims.n);
        workgroupBarrier();
        for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {
            acc = acc + tile_a[lid.y * 16u + kk] * tile_b[kk * 16u + lid.x];
        }
        workgroupBarrier();
    }
    if (row < dims.m && col < dims.n) { out_buf[row * dims.n + col] = acc; }
}
"#
        .into(),
        GpuKernelKind::RmsNorm => r#"struct NormParams { n: u32, eps: f32, _p0: u32, _p1: u32, };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(3) var<uniform> params: NormParams;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn rmsnorm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let base = wid.x * params.n;
    var local_ss: f32 = 0.0;
    for (var i: u32 = tid; i < params.n; i = i + 64u) {
        let v = x[base + i];
        local_ss = local_ss + v * v;
    }
    red[tid] = local_ss;
    workgroupBarrier();
    var stride: u32 = 32u;
    while (stride > 0u) {
        if (tid < stride) { red[tid] = red[tid] + red[tid + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let inv = inverseSqrt(red[0] / f32(params.n) + params.eps);
    for (var i: u32 = tid; i < params.n; i = i + 64u) {
        out_buf[base + i] = x[base + i] * inv * w[i];
    }
}
"#
        .into(),
        GpuKernelKind::Softmax => r#"struct SmParams { n: u32, _p0: u32, _p1: u32, _p2: u32, };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(2) var<uniform> params: SmParams;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn softmax(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let base = wid.x * params.n;
    var lmax: f32 = -3.402823e38;
    for (var i: u32 = tid; i < params.n; i = i + 64u) { lmax = max(lmax, x[base + i]); }
    red[tid] = lmax;
    workgroupBarrier();
    var stride: u32 = 32u;
    while (stride > 0u) {
        if (tid < stride) { red[tid] = max(red[tid], red[tid + stride]); }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let row_max = red[0];
    var lsum: f32 = 0.0;
    for (var i: u32 = tid; i < params.n; i = i + 64u) {
        let e = exp(x[base + i] - row_max);
        out_buf[base + i] = e;
        lsum = lsum + e;
    }
    red[tid] = lsum;
    workgroupBarrier();
    stride = 32u;
    while (stride > 0u) {
        if (tid < stride) { red[tid] = red[tid] + red[tid + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let inv = 1.0 / red[0];
    for (var i: u32 = tid; i < params.n; i = i + 64u) {
        out_buf[base + i] = out_buf[base + i] * inv;
    }
}
"#
        .into(),
        GpuKernelKind::BitNetTernary => r#"struct Dims { m: u32, out_n: u32, k: u32, _pad: u32, };
@group(0) @binding(0) var<storage, read> packed_w: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dims;
@compute @workgroup_size(64)
fn bitnet_ternary(@builtin(global_invocation_id) gid: vec3<u32>) {
    let o = gid.x;
    let r = gid.y;
    if (o >= dims.out_n || r >= dims.m) { return; }
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < dims.k; j = j + 1u) {
        let idx = o * dims.k + j;
        let word = packed_w[idx / 16u];
        let shift = (idx % 16u) * 2u;
        let code = f32(i32((word >> shift) & 3u) - 1);
        acc = acc + x[r * dims.k + j] * code;
    }
    out_buf[r * dims.out_n + o] = acc * scales[o];
}
"#
        .into(),
    }
}

/// Emit CUDA C++ kernel source for the given kernel family.
pub fn emit_cuda(kind: GpuKernelKind) -> String {
    match kind {
        GpuKernelKind::ElementwiseAdd => r#"extern "C" __global__ void mn_elementwise_add(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
"#.into(),
        GpuKernelKind::ElementwiseMul => r#"extern "C" __global__ void mn_elementwise_mul(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * b[i];
}
"#.into(),
        GpuKernelKind::ElementwiseSilu => r#"extern "C" __global__ void mn_elementwise_silu(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = x[i]; out[i] = v / (1.0f + expf(-v)); }
}
"#.into(),
        GpuKernelKind::ElementwiseGelu => r#"extern "C" __global__ void mn_elementwise_gelu(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float c = 0.7978845608f * (v + 0.044715f * v * v * v);
        out[i] = 0.5f * v * (1.0f + tanhf(c));
    }
}
"#.into(),
        GpuKernelKind::MatmulTiled => r#"extern "C" __global__ void mn_matmul_tiled(const float* a, const float* b, float* out, int m, int n, int k) {
    __shared__ float ta[16][16];
    __shared__ float tb[16][16];
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < (k + 15) / 16; ++t) {
        int ac = t * 16 + threadIdx.x;
        int br = t * 16 + threadIdx.y;
        ta[threadIdx.y][threadIdx.x] = (row < m && ac < k) ? a[row * k + ac] : 0.0f;
        tb[threadIdx.y][threadIdx.x] = (br < k && col < n) ? b[br * n + col] : 0.0f;
        __syncthreads();
        for (int kk = 0; kk < 16; ++kk) acc += ta[threadIdx.y][kk] * tb[kk][threadIdx.x];
        __syncthreads();
    }
    if (row < m && col < n) out[row * n + col] = acc;
}
"#.into(),
        GpuKernelKind::RmsNorm => r#"extern "C" __global__ void mn_rmsnorm(const float* x, const float* w, float* out, int n, float eps) {
    __shared__ float red[64];
    int base = blockIdx.x * n;
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < n; i += 64) { float v = x[base + i]; ss += v * v; }
    red[tid] = ss;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid + s]; __syncthreads(); }
    float inv = rsqrtf(red[0] / (float)n + eps);
    for (int i = tid; i < n; i += 64) out[base + i] = x[base + i] * inv * w[i];
}
"#.into(),
        GpuKernelKind::Softmax => r#"extern "C" __global__ void mn_softmax(const float* x, float* out, int n) {
    __shared__ float red[64];
    int base = blockIdx.x * n;
    int tid = threadIdx.x;
    float lmax = -3.402823e38f;
    for (int i = tid; i < n; i += 64) lmax = fmaxf(lmax, x[base + i]);
    red[tid] = lmax;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) { if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]); __syncthreads(); }
    float rmax = red[0];
    float lsum = 0.0f;
    for (int i = tid; i < n; i += 64) { float e = expf(x[base + i] - rmax); out[base + i] = e; lsum += e; }
    red[tid] = lsum;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid + s]; __syncthreads(); }
    float inv = 1.0f / red[0];
    for (int i = tid; i < n; i += 64) out[base + i] *= inv;
}
"#.into(),
        GpuKernelKind::BitNetTernary => r#"extern "C" __global__ void mn_bitnet_ternary(const unsigned char* packed_w, const float* scales, const float* x, float* out, int m, int out_n, int k) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (o >= out_n || r >= m) return;
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) {
        int idx = o * k + j;
        int code = (int)((packed_w[idx >> 2] >> ((idx & 3) * 2)) & 3u) - 1;
        acc += x[r * k + j] * (float)code;
    }
    out[r * out_n + o] = acc * scales[o];
}
"#.into(),
    }
}

fn check_balanced(src: &str, open: char, close: char) -> bool {
    let mut d = 0i64;
    for ch in src.chars() {
        if ch == open {
            d += 1;
        } else if ch == close {
            d -= 1;
            if d < 0 {
                return false;
            }
        }
    }
    d == 0
}

pub fn validate_wgsl_structure(src: &str) -> Result<(), String> {
    if !src.contains("@compute") || !src.contains("@workgroup_size(") || !src.contains("@group(0)")
    {
        return Err("WGSL missing @compute/@workgroup_size/@group(0)".into());
    }
    if src.contains("tile_buf[tid] = tile_buf[tid]") {
        return Err("WGSL contains forbidden no-op placeholder".into());
    }
    if !check_balanced(src, '{', '}') || !check_balanced(src, '(', ')') {
        return Err("WGSL has unbalanced braces/parens".into());
    }
    Ok(())
}

pub fn validate_cuda_structure(src: &str) -> Result<(), String> {
    if !src.contains("__global__") || !src.contains("extern \"C\"") {
        return Err("CUDA missing extern \"C\" __global__ signature".into());
    }
    if !check_balanced(src, '{', '}') || !check_balanced(src, '(', ')') {
        return Err("CUDA has unbalanced braces/parens".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::gpu_contract::{CpuReferenceBackend, GpuBackend};

    #[test]
    fn all_wgsl_and_cuda_kernels_are_valid_and_cpu_parity_holds() {
        for &kind in ALL_GPU_KERNELS {
            let wgsl = emit_wgsl(kind);
            validate_wgsl_structure(&wgsl).unwrap_or_else(|e| panic!("{} WGSL: {e}", kind.name()));
            let cuda = emit_cuda(kind);
            validate_cuda_structure(&cuda).unwrap_or_else(|e| panic!("{} CUDA: {e}", kind.name()));
            assert!(
                wgsl.contains(kind.name()),
                "WGSL missing entry {}",
                kind.name()
            );
            assert!(
                cuda.contains(kind.name()),
                "CUDA missing entry {}",
                kind.name()
            );
        }
        assert!(emit_wgsl(GpuKernelKind::MatmulTiled).contains("workgroupBarrier()"));
        assert!(emit_cuda(GpuKernelKind::MatmulTiled).contains("__syncthreads()"));

        // Verify Python WebGPU worker shader registry CLI works on CPU-only host.
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let worker = root.join("tools/webgpu/mn-webgpu-worker");
        let list = std::process::Command::new("python3")
            .arg(&worker)
            .arg("--list-kernels")
            .output()
            .unwrap();
        assert!(list.status.success());
        let list_txt = String::from_utf8(list.stdout).unwrap();
        for &kind in ALL_GPU_KERNELS {
            assert!(
                list_txt.contains(kind.name()),
                "worker missing {}",
                kind.name()
            );
        }

        // CPU reference backend matmul parity.
        let backend = CpuReferenceBackend::new(1024 * 1024);
        let a = vec![1.0f32, 2.0, 3.0, 4.0];
        let b = vec![5.0f32, 6.0, 7.0, 8.0];
        let c = backend.execute_matmul_f32(&a, &b, 2, 2, 2).unwrap();
        assert_eq!(c, vec![19.0, 22.0, 43.0, 50.0]);
    }
}
