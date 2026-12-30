# C10 Acceptance Decision - Bounded CPU Optimization

**Decision:** `ACCEPTED FOR BOUNDED LOCAL CPU OPTIMIZATION SCOPE`
**Verification date:** 2026-12-12 UTC
**Source baseline before evidence commit:** `394696f7764ea0be871b7a61ed4f042f99b5808a`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Accepted behavior

The current native implementation satisfies the C10 contract for the admitted subset:

- O0, O1, O2 and O3 LLVM/native optimization levels are accepted and exercised.
- `debug` and `release` aliases retain the documented O0/O2 behavior.
- Strict floating-point compilation disables contraction and fast-math assumptions by default.
- The explicit `contract-matmul` option is isolated as a different numerical contract.
- The fixed four-column matmul path preserves ascending contraction order and has a baseline fallback.
- Optimized x86-64 builds use runtime AVX2 capability detection without removing the baseline path.
- Invalid optimization combinations fail deterministically.
- Reference/MNVM/native outputs, statuses and diagnostics agree for the qualified corpus.

## Evidence

- MLIR differential: 23 deterministic modules passed.
- Native differential: 27 cases x O0-O3 passed, including strict and fused-matmul cases.
- Kernel sanitizer/conformance: 3,322 shape/input cases per O0-O3 dispatch lane passed under ASan/UBSan.
- Historical paired kernel gate: `verification/phase18/kernel-a.json` and `kernel-b.json` passed.
- Current paired kernel gate: seeds `21001` and `21002` passed from `verification/c10/`.
- The C10 raw benchmark files preserve host, compiler, ISA, checksum and sample data.

## Not claimed

This decision does not claim a general optimizing compiler, general SIMD support, an AVX2 speedup on all CPUs, non-AVX2/ARM qualification, GPU/NPU behavior, hosted CI execution, cross-platform runtime support, production PGO/LTO/object caching, or signed release provenance.

The external LLVM/MLIR tools remain a required local build prerequisite. No SDK or binary is copied into the repository.

## Release decision

C10 is accepted as a bounded development-phase qualification. The project remains unsuitable for a v1.0 release recommendation because hosted CI, target runtime, signing/provenance, broad backend, and other documented release gates remain open.

```text
RELEASE GATE: HOLD
```
