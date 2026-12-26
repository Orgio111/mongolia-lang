# C07 Acceptance Decision — Bounded Native CPU Compiler

**Decision:** ACCEPTED FOR BOUNDED DEVELOPMENT SUBSET
**Scope:** C07-R1 bounded MLIR/native CPU AOT hardening and local qualification
**Branch:** `security-remediation-20261209`
**Verification baseline before C07:** `d33bccdd1bbb13085d8e2795e3b03a4cd760baaa`
**Verification date:** 2026-12-12
**Target:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Decision

C07-R1 is accepted for bounded compiler development. It hardens and verifies the existing optional Linux x86-64 native AOT path without claiming completion of the long-term general native compiler architecture.

## Accepted scope

- The existing validated-source → typed MIR → bounded MLIR/LLVM → Linux ELF PIE pipeline remains available behind the `mlir` feature.
- Cross-CFG local reads that the bounded emitter cannot safely transport are rejected with a source-spanned `E_MLIR` diagnostic instead of leaking an internal `E_BYTECODE` failure.
- Native AOT honors an explicit `MN_MLIR_OPT` path for `mlir-opt`, canonicalizes it, validates LLVM/MLIR `19.1.7`, and gives that override precedence over `MN_MLIR_TOOLS` for that executable.
- Native runtime stdout failures preserve the underlying operating-system error; allocation/output-buffer failures retain the bounded `Native output failed` diagnostic.
- Regression scripts cover CFG rejection, explicit tool override, incompatible/missing tools, native/VM stdout-failure parity, staging cleanup, output collisions, deterministic ELF behavior, and concurrent publication.
- The documented bounded subset passes local Rust, MLIR differential, native AOT, and workspace regression checks under the declared toolchain.

## Evidence executed

```text
cargo build --locked --release -p mn-cli --features mlir
  PASS
cargo test --locked -p mn-core --features mlir -- --nocapture
  PASS
cargo test --locked -p mn-cli --features mlir -- --nocapture
  PASS
cargo clippy --locked -p mn-cli --features mlir --all-targets -- -D warnings
  PASS
MN_MLIR_TOOLS=/home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin \
MN_MLIR_OPT=/home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin/mlir-opt \
python3 scripts/phase16_mlir.py target/release/mn /home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin
  PASS: 23 deterministic modules and bounded CFG rejection checks
MN_MLIR_TOOLS=/home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin \
python3 scripts/phase17_native.py target/release/mn /home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin --all-levels
  PASS: 27 cases × O0/O1/O2/O3; tool, ABI, ELF, cleanup, failure, CFG, and /dev/full checks
cargo metadata --locked
cargo check --workspace --locked
cargo build --workspace --locked
cargo build --workspace --release --locked
cargo test --workspace --locked
cargo test --workspace --release --locked
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
python3 scripts/verify.py
python3 -m compileall -q scripts tools
git diff --check
  PASS
python3 scripts/security/check_workflows.py
  PASS: workflow policy/static checks
python3 scripts/release/check_sbom.py
  PASS: production identities and archive digests agree
```

The feature-enabled checks used LLVM/MLIR `19.1.7` from the external directory documented in `C07_BUILD_VERIFICATION.md`, together with the isolated Rust `1.100.0` Cargo environment described there.

## Files changed

- `crates/mn-core/src/engine/machine/mlir/ops.rs`
- `crates/mn-cli/src/native/mod.rs`
- `crates/mn-cli/src/native/runtime.rs`
- `scripts/phase16_mlir.py`
- `scripts/phase17_native.py`
- `C07_EXECUTION_PLAN.md`
- `C07_BUILD_VERIFICATION.md`
- `C07_NATIVE_COMPILER_REPORT.md`
- `COMPILER_COMPLETION_MATRIX.md`
- `COMPILER_FEATURE_REGISTRY.json`
- `CURRENT_STATUS.md`
- `LINKER_INTEGRATION.md`
- `MIR_TO_MLIR_LOWERING.md`
- `MLIR_TOOLCHAIN_MATRIX.md`

## Not claimed / deferred

C07 does not implement or qualify:

- general native lowering for loops/back edges, heap values, strings, collections, or arbitrary standard-library calls;
- SSA block arguments or equivalent cross-CFG local transport;
- native C03 multi-field records or arbitrary algebraic data;
- public stable FFI, shared-library generation, callbacks, async/native resource ownership, or unwinding across generated frames;
- Windows, macOS, AArch64, WASM, or hosted GitHub Actions runtime qualification;
- physical Intel GPU/NPU execution, distributed OpenVINO service behavior, or production cross-process cache qualification;
- artifact signing or hosted provenance because no authorized signing key/attestation service was supplied;
- ownership/borrowing, general package registry, or JIT/hybrid execution.

The LLVM/MLIR tools remain external prerequisites and are not repository binaries.

## Remaining release blockers

- Hosted GitHub Actions runtime evidence: `NOT_EXECUTED`.
- Windows/macOS/AArch64/WASM runtime qualification: `NOT_EXECUTED`.
- Physical Intel GPU and NPU qualification: `NOT QUALIFIED`.
- Artifact signing and hosted provenance: `NOT_EXECUTED` / `NOT_AVAILABLE`.
- The intentionally bounded compiler and ecosystem scope documented in `COMPILER_FEATURE_REGISTRY.json` and `KNOWN_LIMITATIONS.md`.

## Final status

C07-R1 is accepted for the bounded development subset. The native CPU feature remains `IMPLEMENTED_PARTIAL`, not a general native compiler completion claim. The project release decision remains:

```text
RELEASE GATE: HOLD
```
