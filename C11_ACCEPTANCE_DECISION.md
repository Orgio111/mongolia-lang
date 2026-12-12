# C11 Acceptance Decision — Bounded Tensor System

**Decision:** `ACCEPTED FOR BOUNDED STATIC RANK-2 TENSOR SCOPE`
**Verification date:** 2026-12-13 UTC
**Source baseline before evidence commit:** `23bcb004bef2977bf9847fbb5c92a80433e3bbaf`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Accepted behavior

The existing tensor implementation satisfies the C11 contract within the supported language boundary:

- Positive, statically known rank-2 `f64` tensors are checked and executed.
- Rectangular literals and exact static annotations are enforced.
- Equal-shape elementwise operations preserve the reference semantics.
- Compatible rectangular matmul preserves row-major accumulation order.
- Transpose and sum agree with the expected tensor values.
- Allocation and work limits produce controlled diagnostics.
- English and Mongolian aliases are semantically equivalent.
- Reference runtime, optimized MNVM, unoptimized MNVM, and MNBC round trips agree.
- C05 explicit immutable tensor move remains compatible with C11 tensor values.

## Evidence

- `cargo test --locked -p mn-core --test c11 -- --nocapture`: 8 passed, 0 failed.
- `cargo test --workspace --locked`: passed.
- `cargo fmt --all -- --check`: passed.
- `cargo clippy --workspace --all-targets --locked -- -D warnings`: passed.
- Debug and release `mn-cli` builds: passed.
- Machine-readable evidence: `verification/c11/C11_TENSOR_CONFORMANCE.json`.

## Not claimed

This decision does not claim rank-0/1/N-dimensional tensors, dynamic or symbolic source shapes, views, strides, broadcasting, device ownership, general tensor dtypes, higher-order AD, physical GPU/NPU qualification, hosted CI, cross-platform runtime qualification, signing, or provenance.

## Release decision

C11 is accepted as a bounded development-phase qualification. The release gate remains held because the project is not an authenticated, cross-platform v1.0 release candidate.

```text
RELEASE GATE: HOLD
```
