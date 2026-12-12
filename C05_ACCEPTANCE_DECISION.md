# C05 Acceptance Decision — Bounded Immutable Lifetime Safety

**Decision:** ACCEPTED FOR BOUNDED DEVELOPMENT SUBSET
**Scope:** C05-R1 runtime scope/resource-boundary hardening
**Branch:** `security-remediation-20261209`
**Baseline before C05:** `22c4bb6aeca53a3dc3d754fd1d8673445e92686b`
**Release gate:** `HOLD`

## Accepted

C05-R1 replaces reference-runtime block-wide environment cloning with a fallible binding stack and lexical checkpoints. The change preserves the v0.1 immutable value model and keeps tensor/string copying at the charged `values::read` boundary.

Verified behavior includes:

- nested branch shadowing and scope isolation;
- loop binder/body cleanup between iterations;
- tensor and string independent-read behavior;
- immutable collection derivation;
- recursive calls and nested scope returns;
- reference/MNVM optimized/MNVM unoptimized/MNBC round-trip parity;
- controlled rejection of unsupported `mut`, `const`, `while`, and `loop` syntax.

## Files

- `crates/mn-core/src/engine/runtime.rs`
- `crates/mn-core/tests/c05.rs`
- `C05_EXECUTION_PLAN.md`
- `C05_SEMANTIC_AMENDMENT.md`
- `C05_ACCEPTANCE_DECISION.md`
- `RUNTIME_MEMORY_MODEL.md`
- `COMPILER_COMPLETION_MATRIX.md`
- `COMPILER_FEATURE_REGISTRY.json`
- `C01_FEATURE_GAP_REPORT.md`
- `KNOWN_LIMITATIONS.md`

## Evidence

Focused evidence executed:

```text
cargo check -p mn-core --locked
  PASS
cargo test -p mn-core --test c05 --locked
  PASS: 5 passed, 0 failed
```

Final validation evidence:

```text
cargo metadata --locked --no-deps --format-version 1
  PASS
cargo fmt --all -- --check
  PASS
git diff --check
  PASS
cargo build --workspace --locked
  PASS
cargo build --workspace --release --locked
  PASS
cargo test --workspace --locked
  PASS
cargo test --workspace --release --locked
  PASS
cargo test --release -p mn-core --test c05 --locked
  PASS: 5 passed, 0 failed
cargo clippy --workspace --all-targets --locked -- -D warnings
  PASS
python3 -m json.tool COMPILER_FEATURE_REGISTRY.json
  PASS
python3 scripts/security/check_workflows.py
  PASS
python3 scripts/release/check_sbom.py
  PASS
```

No test or qualification is converted to `PASS` without execution.

## Not claimed

C05 does not implement or verify:

- source-level ownership, moves, borrowing, or lifetime analysis;
- mutable assignment or references/views;
- Rust-equivalent memory safety;
- whole-process OOM safety;
- native/FFI/device/async resource ownership;
- hosted CI, cross-platform runtime qualification, physical GPU/NPU qualification, artifact signing, or provenance.

## Decision

C05-R1 is accepted as runtime hardening for the current bounded compiler subset. The feature `memory.ownership_borrowing` remains `NOT_IMPLEMENTED`. The release gate remains `HOLD`.
