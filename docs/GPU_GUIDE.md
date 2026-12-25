# Mongolia v1.0.0 GPU Performance Guide (`mn-gpu`)

## 1. Capability Contract (`docs/GPU_CAPABILITY_CONTRACT.md`)
`mn-gpu` defines a unified capability struct negotiated across **CUDA** (PTX 8.0 `sm_80`), **Vulkan** (binary SPIR-V 1.5 `0x07230203`), and **WebGPU** (WGSL):
- `bf16`, `fp16`, `tensor_cores`, `subgroups`, `shared_mem_bytes`, `async_copy`, `persistent_mem`, `int8_dp4a`, `ternary_unpack`.

## 2. Persistent Arena & Zero-Churn Training
- `DeviceMemoryPool` provides stream-ordered slab arena caching, pinned host staging buffers, VRAM high-watermark tracking, and OOM guards.
- `GpuResidentTrainer` keeps weights, activations, gradients, optimizer moments, and loss resident across steps (`0` allocations after Step 1; H2D only for ingest, D2H only for periodic logging).

## 3. Tensor Core & Backward Kernels
- `tools/cuda/v1_tensor_core.cu` and `mn_gpu::ptx` cover tiled `BF16` / `FP16` / `TF32` MMA GEMM with fused epilogues (`Bias`, `BiasSilu`, `BiasGelu`, `BiasResidual`).
- All 6 backward kernels (`matmul`, `rmsnorm`, `rope`, `flash_causal_attention`, `swiglu`, `fused_cross_entropy`) plus fused `AdamW` (weight-decay mask + L2 clip + accumulation) are verified against CPU `f64` central finite differences in `crates/mn-gpu/tests/gpu_suite.rs`.

## 4. Profiling & Host Hardware Notes
Run `mn ai hardware --json` to inspect host CPU/GPU devices. On hosts without physical NVIDIA GPUs or `ncu` perf counters, `mn-gpu::profiler` falls back to CPU/event profiling and saves JSON/Markdown metrics under `benchmarks/gpu/`.

```mn
import std::hardware as hw;
fn main() {
    print(hw::cores());
    print(hw::avx2());
}
```
