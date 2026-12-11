# C03 Acceptance Decision - Multi-field nominal records

**Decision:** ACCEPTED FOR BOUNDED DEVELOPMENT SUBSET
**Branch:** `security-remediation-20261209`
**Working state:** C03 implementation committed; current remediation documentation/checker edits pending commit
**Release gate:** `HOLD`

## Accepted scope

C03 adds multi-field immutable generic records with scalar fields while preserving C02 semantics:

- One scalar generic parameter per record.
- One to sixteen fields, all using that scalar type.
- Generated constructor and named field accessors.
- English and Mongolian source parity.
- Constructor arity/type diagnostics and field visibility/name checks.
- Reference runtime, MNVM, optimized MNVM, and MNBC v5 round-trip parity.
- Existing one-field records and binary enums remain compatible.

C03 does not add ownership, borrowing, mutation, recursive types, mixed field types, arbitrary enums, tuples, general matching, or native/MLIR multi-field lowering.

## Evidence executed

```text
cargo check --locked -p mn-core                                      PASS
cargo test --locked -p mn-core --test c03 -- --nocapture             PASS: 5 passed, 0 failed
cargo test --locked -p mn-core --test phase13 -- --nocapture       PASS: 12 passed, 0 failed
cargo test --locked -p mn-core --lib engine::machine::tests -- --nocapture
                                                                    PASS: 10 passed, 0 failed
cargo metadata --locked --no-deps --format-version 1                       PASS
cargo build --workspace --locked                                             PASS
cargo build --workspace --release --locked                                  PASS
cargo test --workspace --locked                                             PASS
cargo test --workspace --release --locked                                    PASS
cargo clippy --workspace --all-targets --locked -- -D warnings              PASS
cargo fmt --all -- --check                                                   PASS
```

C03 tests cover:

- English and Mongolian two-field records.
- String scalar specialization.
- Reference/MNVM optimized and unoptimized execution.
- MNBC v5 encode/decode round trip, including a function signature containing a multi-field nominal type without a data opcode.
- Empty, duplicate, unknown, wrong-arity, wrong-type, mismatch, enum-field, and >16-field rejection.
- Truncated v5 bytecode rejection.

## Compatibility

MNBC v1-v4 remain decodable for legacy images. Multi-field records and field operations use MNBC v5 arity encoding. A lower-version header cannot carry multi-field data operations.

## Residual risks

- MLIR/native lowering does not support multi-field records.
- Ownership and borrowing are not implemented.
- Hosted CI and Windows/macOS/AArch64/WASM runtime qualification remain open.
- Physical GPU/NPU/OpenVINO hardware/service qualification remains open.
- Current cargo-audit root/fuzz scans pass with zero findings; hosted repetition, signing, and provenance remain open.
- Release remains blocked.

## Decision

C03 is accepted for bounded compiler development. Proceed to C04 only with separate authorization and a new bounded scope.
