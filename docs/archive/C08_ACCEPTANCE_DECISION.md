# C08 Acceptance Decision — Bounded C ABI Interoperability

**Decision:** ACCEPTED FOR BOUNDED DEVELOPMENT SUBSET
**Scope:** C08-R1 private paired C ABI hardening and consumer qualification
**Branch:** `security-remediation-20261209`
**Verification baseline before C08:** `5f5d9437d5e5f980be05bc726f170966e8078d0e`
**Verification date:** 2026-12-12
**Target:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Accepted

C08-R1 hardens the existing Linux x86-64 native executable bridge without widening the language or release contract:

- a shared C/C++ header names the paired ABI status values;
- null trap pointers and nested synchronous calls return `MN_NATIVE_ABI_ERROR` before generated code runs;
- valid invocations clear and then preserve the three-slot trap record;
- Rust distinguishes normal completion, language traps, and ABI errors;
- independent C11 and C++20 consumers compile and execute with warnings treated as errors;
- Phase 16/17 MLIR/native differential coverage remains passing.

## Evidence executed

```text
C11 bridge compile: PASS
C11 independent consumer: PASS
C++20 independent consumer: PASS
cargo test --locked -p mn-core --features mlir -- --nocapture: PASS (54 passed, 0 failed, 4 ignored)
cargo test --locked -p mn-cli --features mlir -- --nocapture: PASS
cargo clippy --locked -p mn-cli --features mlir --all-targets -- -D warnings: PASS
cargo build --locked --release -p mn-cli --features mlir: PASS
scripts/phase16_mlir.py: PASS (23 deterministic modules)
scripts/phase17_native.py --all-levels: PASS (27 cases × 4 profiles plus ABI consumers)
cargo fmt --all -- --check: PASS
git diff --check: PASS
python3 -m compileall -q scripts tools: PASS
```

## Files

- `crates/mn-cli/src/native/native_abi_v1.h`
- `crates/mn-cli/src/native/bridge.c`
- `crates/mn-cli/src/native/mod.rs`
- `crates/mn-cli/src/native/runtime.rs`
- `tools/mlir/native_recovery_test.c`
- `tools/mlir/native_abi_cpp_test.cpp`
- `scripts/phase17_native.py`
- `NATIVE_ABI_SPECIFICATION.md`
- `NATIVE_RUNTIME_INTERFACE.md`
- `C08_EXECUTION_PLAN.md`
- `C08_BUILD_VERIFICATION.md`
- `C08_INTEROPERABILITY_REPORT.md`
- `C08_ACCEPTANCE_DECISION.md`

## Not claimed

C08 does not implement or qualify public user FFI, ownership/borrowing, callbacks, async native calls, shared-library or static-library user output, stable C++ ABI, cross-platform ABI, OpenVINO embedding, hosted CI, physical Intel GPU/NPU execution, distributed OpenVINO services, or artifact signing/provenance.

The ABI header is a development contract for the paired compiler/runtime, not a released library interface.

## Decision

C08-R1 is accepted for bounded compiler development. Native interoperability remains `IMPLEMENTED_PARTIAL`. The release decision remains:

```text
RELEASE GATE: HOLD
```
