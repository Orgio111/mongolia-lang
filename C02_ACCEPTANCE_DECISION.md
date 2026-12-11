# C02 Acceptance Decision — Language Semantics

**Decision:** ACCEPTED FOR BOUNDED DEVELOPMENT SUBSET
**Branch:** `security-remediation-20261209`
**Verification HEAD:** `8fb30456542294745f40af203c5a13b196bf0a25`
**Working state:** C02 implementation committed; current remediation documentation/checker edits pending commit

## Accepted scope

C02 adds and verifies the following `.mn` semantics while preserving immutable bindings and existing scalar/rank-2 tensor boundaries:

- English, Mongolian, and mixed aliases for `if`, `else`, `for`, `in`, `break`, and `continue`.
- `if/else` statements with boolean conditions and lexical branch scopes.
- Scalar `==` for `i64`, `f64`, `bool`, and `string` values of the same type.
- Ordinary `for item in sequence { ... }` bodies over supported integer sequences.
- Nested loops, loop-local binders, `break`, and `continue`.
- Direct recursion with existing depth and fuel limits.
- Path-sensitive return checking and unreachable-statement diagnostics.
- Reference runtime and MNVM/MNBC execution parity for the accepted subset.

MNBC control-flow encoding is version 4. Older supported versions remain decodable. New C02 operations are verified before execution.

## Evidence

Executed in an isolated Cargo environment with the repository's locked dependency graph:

```text
cargo check --locked -p mn-core                                      PASS
cargo test --locked -p mn-core --test c02 -- --nocapture             PASS: 7 passed, 0 failed
cargo test --locked -p mn-core                                      PASS
cargo build --workspace --locked                                    PASS
cargo build --workspace --release --locked                          PASS
cargo test --workspace --locked                                     PASS
cargo clippy --workspace --all-targets --locked -- -D warnings      PASS
cargo fmt --all -- --check                                           PASS
git diff --check                                                    PASS
cargo metadata --locked --no-deps --format-version 1                PASS
```

The C02 integration suite covers bilingual control flow, equality, empty and nested loops, scope, loop controls, recursion, return-path errors, unreachable statements, and reference/MNVM/MNBC parity.

## Files

Implementation:

- `crates/mn-core/src/frontend/ast.rs`
- `crates/mn-core/src/frontend/parser.rs`
- `crates/mn-core/src/frontend/project.rs`
- `crates/mn-core/src/engine/checker.rs`
- `crates/mn-core/src/engine/hir.rs`
- `crates/mn-core/src/engine/runtime.rs`
- `crates/mn-core/src/engine/machine/mod.rs`
- `crates/mn-core/src/engine/machine/lower.rs`
- `crates/mn-core/src/engine/machine/execute.rs`
- `crates/mn-core/src/engine/machine/codec.rs`

Regression tests and specification:

- `crates/mn-core/tests/c02.rs`
- `C02_SEMANTIC_AMENDMENT.md`
- `C02_EXECUTION_PLAN.md`
- `SPEC.md`
- `grammar.ebnf`

## Residual risks and deferred work

C02 does not claim completion of the universal compiler roadmap. The following remain unsupported or unqualified:

- `while`, `loop`, assignment/mutation, closures, ownership, borrowing, and concurrency.
- Native and MLIR lowering for new C02 control flow.
- Control-flow differentiation in AD.
- Physical GPU/NPU execution and OpenVINO hardware/service qualification.
- Hosted CI and Windows/macOS/AArch64/WASM runtime qualification.
- Artifact signing and provenance because release keys are unavailable.
- Current local cargo-audit root/fuzz scans pass with zero findings, but hosted scheduled/release repetition remains open.

Resource limits remain language-level limits, not process isolation. Release status remains:

```text
RELEASE GATE: HOLD
```

## Acceptance

C02 is accepted as a bounded development phase. Proceeding to C03 requires separate authorization and must preserve this tested semantic boundary.
