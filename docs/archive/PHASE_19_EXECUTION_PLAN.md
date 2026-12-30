# Phase 19 · NVIDIA CUDA

Start from the verified Phase 18 development commit. Inventory the real NVIDIA device, compute capability, driver, CUDA toolkit and CI runner. Record compile-only checks separately. Use the strict CPU kernel and MNVM as numerical oracles.

1. Specify contiguous f64/f32 tensor admission, explicit device placement, copy semantics, stream ownership, event completion, allocation overflow and recoverable device errors. Define a versioned host/kernel interface.
2. Compare MLIR GPU/NVVM lowering and a documented CUDA library route. Start with one verified elementwise kernel, then reduction and matmul. Keep CPU-only builds free of GPU dependencies.
3. Test bounds, rank, dtype, zero/unsupported shapes, device loss, OOM, synchronization and lifetime safety on real hardware. Compare exact or explicitly justified tolerance policies. Preserve bilingual diagnostics.
4. Measure warmup, synchronized kernel time, transfer time, end-to-end latency and peak VRAM. Provide toolchain/driver manifest, ABI, correctness and benchmark reports. Require successful execution on a named NVIDIA GPU before claiming a working CUDA backend.
