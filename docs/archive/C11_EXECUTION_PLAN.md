# C11 Execution Plan — Bounded Tensor System Qualification

**Phase:** C11
**Scope:** bounded static rank-2 tensor semantics and backend parity
**Verification date:** 2026-12-13 UTC
**Source baseline before evidence commit:** `23bcb004bef2977bf9847fbb5c92a80433e3bbaf`
**Branch:** `security-remediation-20261209`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Purpose

C11 qualifies the tensor behavior that is already implemented and specified by `SPEC.md`. It does not silently widen the language to N-dimensional, dynamic-shape, view, broadcasting, or device-owned tensors.

The accepted contract is:

- Positive, statically known rank-2 tensors.
- `f64` elements only.
- Rectangular non-empty literals.
- Checked element and byte allocation arithmetic.
- Exact-shape elementwise `+`, `-`, `*`, and `/`.
- `[m,k] @ [k,n]` matrix multiplication with checked output/work limits.
- Compiler-owned `std::tensor` transpose, reduction, and fixed constructors.
- Explicit immutable tensor move as qualified by C05.
- Equivalent English and Mongolian source semantics.

## Execution gates

1. Add focused C11 regression tests without changing the normative tensor scope.
2. Exercise elementwise operations and rectangular matrix multiplication.
3. Exercise transpose, sum, static annotations, and independent tensor reads.
4. Verify reference runtime, optimized MNVM, unoptimized MNVM, and MNBC round-trip parity.
5. Verify malformed/ragged/integer/shape-mismatch inputs return controlled diagnostics.
6. Verify externally assembled invalid tensor types fail checked validation before execution.
7. Verify unsupported dynamic and N-dimensional syntax remains explicitly rejected.
8. Run workspace tests, formatting, strict Clippy, and debug/release CLI builds.
9. Record residual platform, hardware, hosted-CI, and release-authentication gates separately.

## Acceptance criteria

C11 is accepted only for the bounded local tensor scope when:

- All focused C11 tests pass.
- English and Mongolian tensor operations produce identical output.
- Reference, optimized MNVM, unoptimized MNVM, and MNBC outputs agree.
- Rectangular matmul, transpose, and sum agree with the expected row-major result.
- Invalid shape/type/limit cases fail with stable diagnostics before execution.
- No workspace regression, formatting, or strict-Clippy failure is introduced.
- Unsupported broader tensor features remain documented rather than being represented as PASS.

## Explicit non-goals

C11 does not implement or qualify:

- Rank-0, rank-1, or N-dimensional source tensors.
- Dynamic or symbolic source shapes.
- Views, strides, non-contiguous storage, broadcasting, gather/scatter, or device ownership.
- GPU/NPU tensor execution or general native tensor lowering.
- Higher-order or effect-aware automatic differentiation.
- Hosted CI, cross-platform runtime, signing, or release provenance.

## Result

The bounded C11 gates passed. No source-level tensor defect was reproduced, so no speculative tensor architecture change was made. The regression suite and evidence files record the current supported contract and its remaining limits.
