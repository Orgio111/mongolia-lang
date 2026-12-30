# C12 Execution Plan - Bounded Automatic Differentiation Qualification

**Phase:** C12
**Scope:** first-order pure scalar and static rank-2 `f64` automatic differentiation
**Verification date:** 2026-12-13 UTC
**Branch:** `security-remediation-20261209`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Purpose

C12 qualifies the existing automatic-differentiation implementation. It does not widen `SPEC.md` to higher-order AD, control-flow AD, effects, dynamic tensors, or general ownership.

The accepted contract is:

- Unary named differentiable functions.
- `f64` or positive static rank-2 `f64` tensor inputs and outputs.
- `grad` for scalar output.
- `jvp` and `vjp` for scalar and static rank-2 tensor outputs.
- English and Mongolian operator aliases.
- Reference runtime, optimized MNVM, unoptimized MNVM, and MNBC parity.
- Checked graph/code/resource limits.
- Controlled rejection of unsupported targets and invalid seeds.

## Execution gates

1. Add focused Rust regression tests for supported scalar and tensor derivative modes.
2. Verify English/Mongolian aliases produce identical results.
3. Verify repeated graph edges accumulate and disconnected inputs return zero.
4. Verify reference/MNVM/MNBC outputs agree with and without optimization.
5. Verify unsupported types, tensor-output `grad`, recursion, effects, bad seeds, and expansion limits fail before execution.
6. Run independent analytical and centered finite-difference checks through `scripts/phase14_gradients.py`.
7. Repair benchmark artifact discovery without changing benchmark semantics.
8. Run workspace debug/release tests, formatting, strict Clippy, CLI builds, install smoke, and repository verification.
9. Record broader AD and release limitations as non-PASS states.

## Acceptance criteria

C12 is accepted only for the bounded local AD scope when:

- All focused C12 tests pass.
- Scalar `grad`, `jvp`, and `vjp` agree with analytical results.
- Tensor gradients and directional/cotangent products agree with numerical references.
- JVP/VJP duality and repeated-edge accumulation hold.
- English and Mongolian aliases are semantically equivalent.
- Reference, optimized MNVM, unoptimized MNVM, and MNBC outputs agree.
- Unsupported AD inputs return stable diagnostics and no bytecode artifact leaks.
- The benchmark helper resolves Cargo's canonical or single hashed `mn_core` release artifact deterministically.
- No workspace, formatting, or strict-Clippy regression is introduced.

## Explicit non-goals

C12 does not implement or qualify:

- Higher-order or nested differentiation.
- Differentiation through branching, loops, propagation, mutation, or effects.
- Multiple differentiable parameters or first-class derivative values.
- Dynamic, symbolic, rank-0, rank-1, or N-dimensional tensors.
- Broadcasting, views, strides, device memory, or GPU/NPU AD.
- Checkpointing, custom derivative rules, or distributed AD.
- Hosted CI, cross-platform runtime, signing, or release provenance.

## Result

The bounded C12 gates are executed locally on Linux x86-64. The implementation remains `IMPLEMENTED_PARTIAL` by design: supported derivatives are qualified, while unsupported AD expansion and release gates remain documented and held.
