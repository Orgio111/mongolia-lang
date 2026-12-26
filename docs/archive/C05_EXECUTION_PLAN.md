# C05 Execution Plan — Bounded Immutable Move and Lifetime Safety

**Phase:** C05
**Scope:** C05-R1 runtime scope/resource-boundary safety and C05-R2 bounded explicit immutable move
**Baseline:** `22c4bb6aeca53a3dc3d754fd1d8673445e92686b`
**Branch:** `security-remediation-20261209`
**Release gate:** `HOLD`

## Decision boundary

The v0.1 language has immutable bindings, scalar values, rank-2 CPU `f64` tensors, and bounded collection values. C05-R2 adds only explicit `move`/`шилжүүлэх` for local or parameter `string` and rank-2 tensor values. It does not implement general ownership, borrowing, lifetimes, mutation, references, or views, and does not claim a borrow checker.

## Included

1. Replace reference-runtime block environment cloning with one mutable binding stack and lexical checkpoints.
2. Restore every block checkpoint on normal completion, `return`, `break`, `continue`, and `Result` errors.
3. Use fallible reservation when adding bindings.
4. Keep tensor and string copies explicit at `values::read`, where fuel and allocation checks remain applied.
5. Preserve immutable collection derivation and private structural sharing.
6. Qualify reference-runtime, optimized MNVM, unoptimized MNVM, and MNBC round-trip parity.
7. Implement explicit move for the bounded string/tensor subset, including use-after-move diagnostics and MNBC v6 encoding.
8. Keep unsupported general ownership/borrowing/mutation syntax rejected with controlled diagnostics.

## Deferred

- General source-level ownership semantics beyond C05-R2.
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
- Invalid move and unsupported general ownership/mutation syntax return `Result` diagnostics and do not panic.
- Workspace format, metadata, build, test, and strict Clippy checks pass.
- Release remains `HOLD` for hosted CI, cross-platform runtime, physical device, signing, provenance, and general ownership/borrowing gates.
