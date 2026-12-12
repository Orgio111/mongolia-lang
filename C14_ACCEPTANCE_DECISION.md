# C14 Acceptance Decision - Bounded Hybrid Execution

**Decision:** `ACCEPTED FOR BOUNDED HYBRID EXECUTION`
**Verification date:** 2026-12-13 UTC
**Source baseline before C14 evidence:** `e4317382f6de0d3ed977e97e423e6f0057152295`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Accepted

C14 accepts the existing supported execution paths for the recorded Linux scope:

- reference interpreter;
- optimized MNVM;
- unoptimized MNVM;
- verified MNBC compilation, verification, and execution;
- optional bounded Linux x86-64 MLIR/native AOT for the existing supported subset.

The C14 harness passed 13 bilingual/English cases covering scalar arithmetic, control flow, recursion, rank-2 matrix multiplication, runtime failure, and compile-time shape rejection. Existing Phase 12 and Phase 13 differential suites also passed. The optional native lane matched MNVM for the recorded scalar and tensor fixtures; Phase 16/17 suites passed independently.

## JIT decision

JIT and tiered execution remain `DEFERRED_BY_DESIGN`. The repository contains no executable JIT implementation and C14 does not claim one. No Cranelift dependency, hot-function detector, OSR, deoptimizer, runtime code cache, or W^X JIT path was added.

Future JIT work requires the contract in `JIT_ARCHITECTURE.md`, including stable MIR/SSA and ABI boundaries, safe executable-memory transitions, cache identity, guards, deoptimization/rejection semantics, resource limits, differential testing, sanitizer coverage, and reproducible performance evidence.

## Evidence

- `C14_EXECUTION_PLAN.md`
- `C14_BUILD_VERIFICATION.md`
- `JIT_ARCHITECTURE.md`
- `scripts/c14_hybrid_conformance.py`
- `verification/c14/C14_HYBRID_CONFORMANCE.json`
- `scripts/phase12_diff.py`
- `scripts/phase13_project_conformance.py`
- `scripts/phase16_mlir.py`
- `scripts/phase17_native.py`

## Remaining boundaries

Hosted CI, cross-platform runtime, physical NPU, distributed OpenVINO service behavior, artifact signing/provenance, WebGPU dependency availability, and broad compiler features remain outside this acceptance decision. These states must not be converted to `PASS` by C14 documentation.

## Release decision

C14 is accepted only as a bounded development-phase qualification. The project remains:

```text
RELEASE GATE: HOLD
```
