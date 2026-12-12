# C12 Acceptance Decision - Bounded Automatic Differentiation

**Decision:** `ACCEPTED FOR BOUNDED FIRST-ORDER AD SCOPE`
**Verification date:** 2026-12-13 UTC
**Source baseline before evidence commit:** `f56a232e7937da1f4a8b339bdb9644f25e0849ef`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Accepted behavior

The existing AD implementation satisfies the C12 contract within the supported language boundary:

- Unary named pure functions over `f64` or positive static rank-2 `f64` tensors are differentiated.
- `grad` returns scalar-output gradients.
- `jvp` returns forward directional derivatives.
- `vjp` returns reverse cotangents.
- Repeated graph edges accumulate correctly.
- Structurally disconnected inputs receive zero derivatives of their own shape.
- English and Mongolian aliases are semantically equivalent.
- Reference runtime, optimized MNVM, unoptimized MNVM, and MNBC outputs agree.
- Analytical and centered finite-difference checks pass within the recorded bounds.
- Unsupported types, tensor-output `grad`, recursion, effects, invalid seeds, and expansion over-budget return controlled diagnostics.

## Evidence

- `cargo test --locked -p mn-core --test c12 -- --nocapture`: 6 passed, 0 failed.
- Workspace debug and release tests: passed.
- Formatting and strict Clippy: passed.
- Debug and release CLI builds: passed.
- `scripts/phase14_gradients.py`: passed 24 scalar and 6 tensor coordinate checks.
- `scripts/phase14_benchmark.py`: passed two rounds over 12 workloads after deterministic Cargo artifact resolution fix.
- `scripts/verify.py` and `scripts/verify_install.py`: passed.
- Machine-readable evidence: `verification/c12/C12_AD_CONFORMANCE.json`.

## Not claimed

This decision does not claim higher-order or nested AD, branching/loop/effect/mutation differentiation, multi-parameter AD, dynamic or N-dimensional tensor AD, device/GPU/NPU AD, checkpointing, custom derivative rules, hosted CI, cross-platform runtime, signing, or provenance.

## Release decision

C12 is accepted as a bounded development-phase qualification. The release gate remains held because hosted CI, cross-platform runtime, Intel NPU, signing/provenance, broader backend, and intentionally unsupported compiler scope remain open.

```text
RELEASE GATE: HOLD
```
