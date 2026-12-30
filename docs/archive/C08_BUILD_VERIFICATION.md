# C08 Build Verification — Bounded C ABI Interoperability

**Status date:** 2026-12-12
**Phase:** C08-R1
**Verification baseline before C08:** `5f5d9437d5e5f980be05bc726f170966e8078d0e`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Environment

- Rust/Cargo: `1.100.0`
- LLVM/MLIR tools: `19.1.7`
- Native compiler: GCC `16.2.1` (`cc`)
- C++ consumer compiler: GCC `16.2.1` (`c++`)
- External tools: `/home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin`
- Isolated Cargo variables: user-global wrapper/nightly flags cleared

## Commands and results

| Command | Result | Evidence |
|---|---|---|
| `cc -std=c11 -Wall -Wextra -Werror -fno-fast-math -I crates/mn-cli/src/native -c crates/mn-cli/src/native/bridge.c` | `PASS` | ABI bridge compiles without warnings. |
| C11 independent consumer compile/run | `PASS` | `tools/mlir/native_recovery_test.c` checks trap, reset, null, and nested-call behavior. |
| C++20 independent consumer compile/run | `PASS` | `tools/mlir/native_abi_cpp_test.cpp` consumes the C header and checks same behavior. |
| `cargo test --locked -p mn-core --features mlir -- --nocapture` | `PASS` | 54 passed, 0 failed, 4 ignored. |
| `cargo test --locked -p mn-cli --features mlir -- --nocapture` | `PASS` | Native/CLI tests passed; CLI integration cases passed. |
| `cargo clippy --locked -p mn-cli --features mlir --all-targets -- -D warnings` | `PASS` | No warnings. |
| `cargo build --locked --release -p mn-cli --features mlir` | `PASS` | Feature-enabled release CLI built. |
| `python3 scripts/phase16_mlir.py target/release/mn $MN_MLIR_TOOLS` | `PASS` | 23 deterministic modules and negative/tool/location checks. |
| `python3 scripts/phase17_native.py target/release/mn $MN_MLIR_TOOLS --all-levels` | `PASS` | 27 cases × O0/O1/O2/O3 plus ABI consumer checks and existing ELF/failure checks. |
| `git diff --check` | `PASS` | No whitespace errors. |
| `python3 -m compileall -q scripts tools` | `PASS` | Python verification scripts compile. |
| `cargo fmt --all -- --check` | `PASS` | Rust formatting. |

## Implemented C08 changes

- `crates/mn-cli/src/native/native_abi_v1.h` defines the paired ABI status enum and C/C++ declarations.
- `crates/mn-cli/src/native/bridge.c` validates the trap pointer and active invocation state, clears valid trap slots, and returns explicit ABI status values.
- `crates/mn-cli/src/native/runtime.rs` distinguishes normal completion, language traps, and ABI errors.
- `crates/mn-cli/src/native/mod.rs` embeds the same ABI header into native staging output.
- `tools/mlir/native_recovery_test.c` is an independent C11 consumer fixture.
- `tools/mlir/native_abi_cpp_test.cpp` is an independent C++20 consumer fixture using C linkage from the header.
- `scripts/phase17_native.py` compiles/runs both consumers as part of native qualification.
- `NATIVE_ABI_SPECIFICATION.md` and `NATIVE_RUNTIME_INTERFACE.md` document the private bounded contract.

## Qualification boundary

This is local Linux x86-64 qualification of the private paired ABI. It does not qualify Windows, macOS, AArch64, WASM, public user FFI, shared-library ABI stability, callbacks, async execution, ownership transfer, hosted GitHub Actions, artifact signing/provenance, physical Intel GPU/NPU, or distributed OpenVINO behavior.

```text
RELEASE GATE: HOLD
```
