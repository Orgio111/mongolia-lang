# C10 Execution Plan - Bounded CPU Hyper-Performance

**Phase:** C10
**Scope:** strict CPU optimization and bounded native performance qualification
**Target:** Linux `x86_64-unknown-linux-gnu`
**Source baseline:** `394696f7764ea0be871b7a61ed4f042f99b5808a`
**Verification date:** 2026-12-12 UTC
**Release gate:** `HOLD`

## Purpose

C10 qualifies the CPU optimization behavior that is already implemented in the bounded native AOT path. It does not widen the Mongolia language, native compiler, tensor rank, or supported target matrix.

The supported contract is:

- LLVM/MLIR O0, O1, O2 and O3 native pipelines.
- `debug` as O0 and `release` as O2.
- Strict IEEE-style floating-point behavior by default.
- No implicit FMA contraction in strict builds.
- An explicit `contract-matmul` artifact mode with a separate numerical contract.
- A fixed four-column matrix kernel with baseline fallback and runtime AVX2 selection on optimized x86-64 builds.
- Differential behavior against the reference/MNVM path for the admitted native subset.

## Execution gates

1. Build the MLIR-enabled CLI with the pinned Rust environment.
2. Run the bounded MLIR differential suite.
3. Run the native suite at O0-O3, including strict and explicit fused-matmul modes.
4. Run the C bridge kernel checks under AddressSanitizer and UndefinedBehaviorSanitizer.
5. Exercise runtime dispatch and the forced baseline path over the same numerical corpus.
6. Collect two independent, pinned-core benchmark samples on the current host.
7. Require the existing strict 4x4 performance gate without relaxing numerical checks.
8. Record unsupported hardware and release evidence as `NOT_EXECUTED`, `BLOCKED`, or `NOT QUALIFIED` rather than PASS.

## Acceptance criteria

C10 is accepted only for the bounded local scope when all of the following are true:

- All admitted native cases match the expected status, stdout and stderr at O0-O3.
- Strict and forced-baseline kernel paths pass the same 3,322 shape/input cases.
- Sanitizer runs report no memory or undefined-behavior failure.
- The strict 4x4 gate passes on two distinct seeds with matching host/toolchain identity.
- Unsupported optimization flags remain deterministic diagnostics.
- The default strict path remains unchanged by the optional fused numerical mode.

## Explicit non-goals

C10 does not qualify general SIMD/vectorization, non-AVX2 hardware, ARM targets, GPU/NPU execution, cross-platform runtime behavior, hosted CI, production PGO/LTO/object caching, thermal stability, hardware-counter accuracy, or v1.0 release provenance.

Those items remain separate gates. The current implementation remains the bounded Linux x86-64 native subset documented in `CPU_OPTIMIZATION_SPECIFICATION.md` and `SIMD_TARGET_MATRIX.md`.

## Result

The bounded C10 gates were executed successfully. No source-level optimizer defect was reproduced, so no speculative optimizer rewrite was made. The evidence and acceptance decision are recorded in `C10_BUILD_VERIFICATION.md` and `C10_ACCEPTANCE_DECISION.md`.
