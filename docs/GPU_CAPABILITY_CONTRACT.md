# GPU Capability Contract & Persistent Memory Pool (`MNG3`)

This document specifies Mongolia's hardware-neutral GPU backend contract implemented in `crates/mn-core/src/engine/gpu_contract.rs` and the kernel emitters implemented in `crates/mn-core/src/engine/gpu_emitters.rs`.

## 1. Runtime Capability Descriptor (`GpuCapabilities`)

Every GPU backend (`CUDA`, `Vulkan`, `WebGPU`, `OpenVINO`, or `CpuReference`) reports an explicit capability struct before any kernel launch or allocation:

| Field | Type | Meaning |
|---|---|---|
| `backend` | `String` | Backend identifier (`cuda`, `webgpu`, `vulkan`, `openvino`, `cpu-reference`) |
| `bf16` | `bool` | Native `bfloat16` storage/compute support |
| `fp16` | `bool` | Native IEEE `binary16` support |
| `tensor_cores` | `bool` | Matrix-multiply accelerator units (e.g. WMMA / MMA) |
| `subgroups` | `bool` | Subgroup/warp shuffle reductions |
| `shared_mem_bytes` | `usize` | Per-workgroup shared/LDS memory budget in bytes |
| `async_copy` | `bool` | Asynchronous global-to-shared copy (`cp.async` or equivalent) |
| `persistent_pool` | `bool` | Supports `MNG3` zero-realloc persistent slab pooling |
| `int8_dp4a` | `bool` | 4-way INT8 dot-product acceleration |
| `ternary_unpack` | `bool` | Fused 2-bit ternary `{-1, 0, +1}` BitNet 1.58b unpack |
| `vram_budget_bytes` | `u64` | Hard device memory budget enforced before every allocation |

## 2. Negotiation Rules (Zero Silent Corruption)

1. `negotiate(caps, req)` compares every required precision and feature bit strictly.
2. If a requested feature (such as `bf16`, `fp16`, `tensor_cores`, `int8_dp4a`, or `shared_mem_bytes`) is unsupported on the target backend, negotiation MUST return `CapabilityVerdict::Rejected { code: "E_GPU_CAP", reasons }` or `CapabilityVerdict::CpuFallback { reason }` — never silently down-casting precision or dropping bounds checks.
3. On CPU-only hosts without physical GPU drivers, `CpuReference` executes every kernel through the AVX2+FMA / NEON / scalar reference path in `crates/mn-core/src/simd.rs`.

## 3. `MNG3` Persistent Slab Pool (`Mng3SlabPool`)

- Aligns every allocation to `256` bytes and rounds sizes into power-of-two slab classes (`>= 256` bytes).
- Tracks `active_bytes`, `pooled_bytes`, `high_watermark_bytes`, `total_slab_allocations`, and `reused_allocations`.
- Within steady-state training/inference steps (`begin_step()` / `alloc()` / `release()` / `end_step()`), released slabs return immediately to their size-class free list, guaranteeing **zero new slab allocations (`alloc_churn == 0`)** across repeated steps of the same shape.
- When a new slab would exceed `vram_budget_bytes`, idle slabs from other classes are evicted first; if still insufficient, `OutOfVram { requested, used, budget }` is returned deterministically (never OOM-crashing the process).

## 4. Emitted Kernel Coverage (`gpu_emitters.rs`)

Both WGSL compute shaders and CUDA C++ kernel sources are emitted and structurally validated on CPU-only hosts:

1. Elementwise (`add`, `mul`, `silu`, `gelu`)
2. Tiled shared-memory Matrix Multiplication
3. Workgroup-reduction `RMSNorm`
4. Numerically stable max-subtracted `Softmax`
5. 2-bit packed ternary `BitNet 1.58b` matrix multiplication
