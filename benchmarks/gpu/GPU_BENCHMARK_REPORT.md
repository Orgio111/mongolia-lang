# GPU / Device Benchmark & Event Profile Report

- **Execution mode:** `cpu_simd_conformance_fallback (no physical GPU on VM)`
- **nsys / ncu:** `false` / `false`
- **GEMM size:** `128x128x128`
- **Scalar GEMM:** `14.3386 ms`
- **SIMD (AVX2+FMA) GEMM:** `16.3711 ms` (`0.88x`, `0.26 GFLOPS/s`, est `0.01 GB/s`)
- **BF16 Tensor Core (emulated FP32 acc) + BiasSiLU:** `16.1581 ms`
- **Resident Training Step:** `0.2827 ms/step`
- **Arena Peak Bytes:** `19712` bytes
- **Allocs after Step 1:** `0` (zero steady-state churn)
- **Slab Reuses:** `10`
