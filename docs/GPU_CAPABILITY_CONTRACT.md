# Mongolia GPU Capability Contract (`docs/GPU_CAPABILITY_CONTRACT.md`)

All device backends (`CUDA`, `Vulkan`, `WebGPU`) implement the unified `GpuBackend` trait and expose an explicit `GpuCapabilities` record negotiated before kernel dispatch.

## Capability Fields

| Field | Type | Description |
|-------|------|-------------|
| `bf16` | `bool` | Native bfloat16 storage & arithmetic support |
| `fp16` | `bool` | Native IEEE binary16 storage & arithmetic support |
| `tensor_cores` | `bool` | Matrix-multiply-accumulate hardware units (`wmma`/`mma.sync`, coop matrix) |
| `subgroups` | `bool` | Warp / subgroup shuffle & reduction primitives |
| `shared_mem_bytes` | `usize` | Per-workgroup / per-CTA shared memory budget |
| `async_copy` | `bool` | Asynchronous global-to-shared memory copy (`cp.async` or equivalent) |
| `persistent_mem` | `bool` | Stream-ordered persistent slab arena / device-resident training buffers |
| `int8_dp4a` | `bool` | Packed 4x INT8 dot-product accumulate (`__dp4a` / `dot4I8Packed`) |
| `ternary_unpack` | `bool` | Fast BitNet 1.58-bit ternary (`{-1,0,+1}`) unpacking kernel |

## Deterministic Negotiation & Fallback Rules

1. **Precision fallback chain:** `BF16` -> `FP16` (if `caps.fp16`) -> `FP32` (always supported).
2. **TF32 fallback chain:** `TF32` -> `FP32` when `caps.tensor_cores == false`.
3. **MatMul kernel selection:**
   - `tensor_cores && (bf16 || fp16)` -> `KernelPath::TensorCoreMma`
   - `shared_mem_bytes >= 16384` -> `KernelPath::TiledSharedMem`
   - otherwise -> `KernelPath::PortableSimdFallback`
4. **Honesty guarantee:** A backend MUST NEVER report `tensor_cores = true` or `bf16 = true` hardware acceleration without an actual probed hardware device confirming it (`libcuda.so.1` / `libvulkan.so.1` / WebGPU adapter probe). When no physical GPU is attached, backends report `hardware_present = false` and execute via the verified CPU/SIMD conformance engine while emitting and validating real PTX / SPIR-V 1.5 / WGSL kernels.
