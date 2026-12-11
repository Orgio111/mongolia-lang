# C04 Acceptance Decision — Two-Parameter Scalar Generic Functions

**Decision:** ACCEPTED FOR BOUNDED DEVELOPMENT SUBSET
**Branch:** `security-remediation-20261209`
**Working state:** C04 implementation committed; current remediation documentation/checker edits pending commit
**Verification HEAD:** `8fb30456542294745f40af203c5a13b196bf0a25`
**Release gate:** `HOLD`

## Accepted scope

C04 extends function-level finite scalar generics to two independent parameters while preserving C03 nominal data and the existing unary trait model:

- One or two independent scalar function parameters.
- Four admitted scalar types: `i64`, `f64`, `bool`, `string`.
- Inferred and explicit comma-separated type selection.
- Deterministic eager specialization, bounded at 16 combinations.
- Exact ordered argument matching with no implicit numeric conversion.
- English/Mongolian semantic parity.
- Existing unary local trait-bound compatibility.
- Reference runtime, optimized MNVM, unoptimized MNVM, and MNBC decode/execute parity.
- Controlled diagnostics for duplicate parameters, over-limit declarations, wrong selections, wrong arguments, and invalid generic bodies.

C04 does not add mixed-parameter nominal records, ownership, borrowing, associated types, blanket implementations, trait objects, const/shape generics, native multi-field lowering, or hardware qualification.

## Evidence executed

```text
cargo metadata --locked --no-deps --format-version 1
  PASS
cargo check --locked -p mn-core
  PASS
cargo test --locked -p mn-core --test c04 -- --nocapture
  PASS: 6 passed, 0 failed
cargo test --locked -p mn-core --test c03 -- --nocapture
  PASS: 5 passed, 0 failed
cargo test --locked -p mn-core --test phase13 -- --nocapture
  PASS: 12 passed, 0 failed
cargo test --locked -p mn-core --lib engine::machine::tests -- --nocapture
  PASS: 10 passed, 0 failed
cargo build --workspace --locked
  PASS
cargo build --workspace --release --locked
  PASS
cargo test --workspace --locked
  PASS
cargo test --workspace --release --locked
  PASS
cargo clippy --workspace --all-targets --locked -- -D warnings
  PASS
cargo fmt --all -- --check
  PASS
python3 -m json.tool COMPILER_FEATURE_REGISTRY.json
  PASS
git diff --check
  PASS
```

The C04 integration tests cover:

- Inferred two-parameter generic calls.
- English and Mongolian forms.
- Explicit `<i64,string>` and `<string,bool>` selection.
- All 16 scalar-pair specializations.
- Reference/MNVM optimized and unoptimized execution.
- MNBC encode/decode execution parity.
- Wrong explicit arity and wrong runtime argument type.
- Duplicate and over-limit parameter diagnostics.
- Generic body type errors.
- Existing unary trait-bound behavior, including a bound attached to the first slot of a two-parameter function.

## Residual risks and blockers

- Generic specialization is intentionally eager and can increase compile time/code size within existing project limits.
- Generic records remain one-parameter same-scalar C03 data; mixed layouts are not implemented.
- Ownership/borrowing, associated types, trait objects, and general coherence remain open.
- Native/MLIR qualification remains bounded and external-toolchain dependent.
- Hosted CI, Windows/macOS/AArch64/WASM runtime qualification, physical GPU/NPU/OpenVINO hardware/service execution, signing, and provenance remain open. Current local cargo-audit root/fuzz scans pass with zero findings; current bounded MLIR/OpenVINO checks pass within documented scope.

## Decision

C04 is accepted for bounded compiler development. Proceed to a later phase only with separate authorization and a new bounded scope. This decision is not a v1.0 release approval; the release gate remains `HOLD`.
