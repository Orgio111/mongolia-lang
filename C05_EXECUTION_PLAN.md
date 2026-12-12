# C05 Execution Plan — Bounded Immutable Lifetime Safety

**Phase:** C05
**Scope:** C05-R1, immutable value and runtime scope/resource-boundary safety
**Baseline:** `22c4bb6aeca53a3dc3d754fd1d8673445e92686b`
**Branch:** `security-remediation-20261209`
**Release gate:** `HOLD`

## Decision boundary

The v0.1 language has immutable bindings, scalar values, rank-2 CPU `f64` tensors, and bounded collection values. It does not implement source-level ownership, borrowing, lifetimes, mutation, references, or views. C05 therefore hardens the existing runtime without adding Rust-like syntax or claiming a borrow checker.

## Included

1. Replace reference-runtime block environment cloning with one mutable binding stack and lexical checkpoints.
2. Restore every block checkpoint on normal completion, `return`, `break`, `continue`, and `Result` errors.
3. Use fallible reservation when adding bindings.
4. Keep tensor and string copies explicit at `values::read`, where fuel and allocation checks remain applied.
5. Preserve immutable collection derivation and private structural sharing.
6. Qualify reference-runtime, optimized MNVM, unoptimized MNVM, and MNBC round-trip parity.
7. Keep unsupported ownership/mutation syntax rejected with controlled diagnostics.

## Deferred

- Source-level move semantics.
- Borrow checking and lifetime inference.
- Mutable references, views, assignment, and `unsafe` language boundaries.
- Whole-process memory/OOM guarantees.
- Async, device, FFI, and distributed resource ownership.
- General compiler resource isolation.

## Acceptance gates

- No block-wide visible-value clone remains in the reference runtime.
- Nested branch and loop bindings do not leak or change outer bindings.
- Tensor/string reads retain independent-copy behavior and budget accounting.
- Collection updates leave the original value unchanged.
- Supported programs match reference, optimized MNVM, unoptimized MNVM, and MNBC decode/execute.
- Unsupported ownership/mutation syntax returns `Result` diagnostics and does not panic.
- Workspace format, metadata, build, test, and strict Clippy checks pass.
- Release remains `HOLD` for hosted CI, cross-platform runtime, physical device, signing, and provenance gates.
