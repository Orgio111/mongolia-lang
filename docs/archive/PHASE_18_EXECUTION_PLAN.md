# Phase 18 · CPU optimization and performance validation

Start from the verified Phase 17 development commit. Preserve the native ABI 1 corpus, bytecode compatibility, bilingual error equality and independent-build comparison. Keep strict numerical semantics as the default.

1. Freeze workloads and regression budgets for native build time, object/executable size, peak RSS and runtime. Measure larger admitted kernels separately from process startup. Scope strings, dynamic memory and collections according to verified support.
2. Profile the costs of launching LLVM tools, rebuilding the runtime, linking and executing scalar/matrix kernels. Try a reusable versioned runtime object or archive with ABI, toolchain and target included in its cache key. Compare warm and cold builds.
3. Test O0/O1/O2/O3 pass sets with signed zero, infinities, NaNs, checked integers, failure ordering and aliasing. Use differential tests against MNVM and independent numerical references. Benchmark against an optimized CPU library before adding BLAS dispatch.
4. Isolate hardware feature detection, SIMD, PGO and LTO experiments. Require native hardware evidence before making ISA claims. Keep public distribution gated separately.

Deliver CPU_OPTIMIZATION_SPECIFICATION.md, SIMD_TARGET_MATRIX.md, PGO_LTO_GUIDE.md, BENCHMARK_SUITE.md, PERFORMANCE_REGRESSION_POLICY.md and V0.4_RELEASE_READINESS.md. The gate requires at least one reproducible representative improvement with no semantic regression.
