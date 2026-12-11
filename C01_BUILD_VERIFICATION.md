# C01 Build Verification

**Pre-remediation baseline HEAD:** `3c8a983b567bda4c64bf8bc84446d613f638cf09`
**Branch:** `security-remediation-20261209`
**Date:** 2026-12-10
**Environment:** Linux x86-64, CachyOS, glibc 2.44, pinned Rust `1.100.0` (`rustc 1.100.0`, `cargo 1.100.0`); commands used isolated HOME/Cargo config to avoid user-global nightly-only flags

## Current remediation status

This report is being refreshed for the current remediation work. The previous SDK/MLIR results below are historical local qualification evidence, not evidence from the current shell environment.

| Current check or prerequisite | Status | Evidence / limit |
|---|---|---|
| Default workspace metadata/build/test | PASS | Clean Cargo environment on local Linux x86-64 |
| Formatting and strict Clippy | PASS | Current remediation validation |
| OpenVINO SDK-backed build/test | BLOCKED | `OPENVINO_ROOT`, `openvino.h`, and `libopenvino_c.so.2540` are unavailable |
| OpenVINO Python conformance | NOT_EXECUTED | Optional `numpy`, `onnx`, and `openvino` modules are unavailable in the current Python environment |
| MLIR execution qualification | NOT_EXECUTED | No verified `mlir-opt` 19.1.7 is available; `--features mlir` only compiles the Rust path |
| C bridge editor-stub compile | PASS | `clang -std=c11 -Wall -Wextra -Werror ... bridge.c` without SDK headers |
| Dependency advisory scan | NOT_EXECUTED | `cargo-audit` is not installed in the current PATH |
| Hosted CI, physical GPU/NPU, signing/provenance | NOT_EXECUTED | Requires external runners, hardware, or authorized keys |

The current release recommendation remains `RELEASE GATE: HOLD`.

## Historical/local qualification snapshot (not current environment)

| Verification | Result | Boundary |
|---|---|---|
| Locked metadata | PASS | Workspace metadata and package identities resolved |
| Debug workspace build | PASS | Default members/workspace on local Linux target |
| Release workspace build | PASS | Default members/workspace on local Linux target |
| Debug workspace tests | PASS | All executed tests passed; 3 `mn-core` tests remained ignored by design |
| Release workspace tests | PASS | All executed release tests passed |
| Formatting | PASS | `cargo fmt --all -- --check` |
| Strict Clippy | PASS | Default workspace/all targets, warnings denied |
| All-features without OpenVINO SDK | BLOCKED | Expected optional SDK environment failure |
| All-features with OpenVINO SDK | PASS | Local OpenVINO 2025.4.0 SDK supplied |
| All-features Clippy with SDK | PASS | Local OpenVINO 2025.4.0 SDK supplied |
| MLIR/native qualification | PASS (recorded local qualification) | LLVM/MLIR 19.1.7 bounded Linux CPU scope |
| Verification scripts | PASS | Current local scripts executed successfully |
| Dependency advisory scan | PASS | `cargo-audit 0.22.1`; root and fuzz lockfiles scanned serially, zero advisories |
| Hosted CI | NOT_EXECUTED | Local evidence only; hosted runner/billing availability remains a gate |
| Baseline benchmark | PASS | Corrected Python runtime loader path used |

A PASS applies only to the stated boundary. It does not qualify unsupported platforms, physical GPU/NPU execution, a general native compiler, or a signed release.

## 2. Exact commands and outcomes

### Locked metadata

```sh
cargo metadata --locked
```

**Result: PASS.** The workspace resolved five packages and the locked dependency graph.

### Default workspace builds

```sh
cargo build --workspace --locked
cargo build --workspace --release --locked
```

**Result: PASS.** Debug and release workspace builds completed on `x86_64-unknown-linux-gnu` with pinned Rust 1.100.0 and isolated Cargo configuration.

### Default workspace tests

```sh
cargo test --workspace --locked
cargo test --workspace --release --locked
```

**Result: PASS.** Both debug and release runs passed. The debug run included:

- `mn-cli` unit tests: 1 passed.
- `mn-cli` integration tests: 15 passed.
- `mn-cli` phase12 tests: 1 passed.
- `mn-cli` phase13 tests: 2 passed.
- `mn-core` unit tests: 50 passed, 3 ignored.
- `mn-core` checked-program tests: 3 passed.
- `mn-core` phase11 tests: 5 passed.
- `mn-core` phase12 tests: 4 passed.
- `mn-core` stress tests: 3 passed.
- `mn-lsp` tests: 4 passed.
- `mn-train` tests: 13 passed.
- Documentation tests: 1 passed.

The release run also passed, including the release-only Phase 13 suite of 12 tests. No test failure was observed. `python3 scripts/verify.py` also passed all listed `.mn` examples and reran workspace build/test/format/Clippy.

### Formatting and linting

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
```

**Result: PASS.** No formatting drift or denied Clippy warning remained in the default workspace.

## 3. Optional OpenVINO feature matrix

### Expected blocked command without SDK

```sh
cargo test --workspace --all-features --locked
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
```

**Result: BLOCKED by environment.** `crates/mn-backend-openvino/build.rs` requires:

```text
OPENVINO_ROOT=/path/to/OpenVINO-2025.4.0-SDK
```

The observed diagnostic was:

```text
set OPENVINO_ROOT to the OpenVINO 2025.4.0 SDK directory
```

This is an explicit optional SDK prerequisite, not a default-workspace source failure.

### SDK-qualified commands

```sh
OPENVINO_ROOT=/tmp/mn-openvino-2025.4.0/root/openvino \
LD_LIBRARY_PATH=/tmp/mn-openvino-2025.4.0/root/openvino/libs \
cargo test --workspace --all-features --locked

OPENVINO_ROOT=/tmp/mn-openvino-2025.4.0/root/openvino \
LD_LIBRARY_PATH=/tmp/mn-openvino-2025.4.0/root/openvino/libs \
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
```

**Result: PASS.** The SDK-qualified test and Clippy runs completed. OpenVINO-specific tests, `mn-infer` tests, MLIR feature tests, and native feature tests were included within this environment-qualified run. The ignored MLIR differential test remains ignored unless its runner library/tool environment is supplied explicitly.

The local OpenVINO conformance command also passed:

```sh
env LD_LIBRARY_PATH=/tmp/mn-python313/usr/lib:/tmp/mn-openvino-2025.4.0/root/openvino/libs \
OPENVINO_ROOT=/tmp/mn-openvino-2025.4.0/root/openvino \
/tmp/mn-openvino-venv313/bin/python \
tools/openvino/conformance.py target/release/mn-infer
```

The conformance boundary covered static Add, dynamic batch, quantize/dequantize, ONNX/IR, invalid shape/extent, missing model, unavailable NPU handling, cache behavior, and CPU/GPU enumeration. The adapter now caps in-process concurrent requests at `MAX_CONCURRENT_REQUESTS = 4`; `request_limit_blocks_after_bound` passes. This does not qualify physical GPU/NPU numerical execution, cancellation, persistent sessions, cache corruption/concurrency, or distributed service semantics.

## 4. MLIR/native evidence

The local optional toolchain reported LLVM/MLIR `19.1.7` from `/tmp/mn-llvm-19.1.7/bin`. Recorded qualification commands were:

```sh
cargo build --locked --release -p mn-cli --features mlir
python3 scripts/phase16_mlir.py target/release/mn /tmp/mn-llvm-19.1.7/bin
python3 scripts/phase17_native.py target/release/mn /tmp/mn-llvm-19.1.7/bin --all-levels
python3 scripts/phase18_kernel_check.py
```

And the ignored runner differential was executed with its explicit runner environment:

```sh
rustc --edition=2021 --crate-type=cdylib -O \
  tools/mlir/runner.rs -o target/libmn16_runner.so

MN_MLIR_TOOLS=/tmp/mn-llvm-19.1.7/bin \
MN_MLIR_RUNNER_LIB=$PWD/target/libmn16_runner.so \
cargo test --locked -p mn-core --features mlir \
  mlir_cfg_runner_differential -- --ignored
```

Recorded results:

- Phase 16: 23 deterministic modules verified, converted, and executed against MNVM.
- Phase 17: 27 cases across four profiles matched MNVM.
- Phase 18: 3,322 shape/input cases passed per optimization/dispatch lane.
- MLIR CFG runner differential: 1 passed.

These results qualify the documented bounded Linux x86-64 subset only.

## 5. Repository verification scripts

The following completed successfully in the current local baseline:

```sh
python3 scripts/verify.py
python3 scripts/verify_install.py
python3 scripts/security/check_workflows.py
python3 scripts/release/check_sbom.py
```

Observed outcomes:

- Recorded English/Mongolian examples and negative cases passed.
- Installation, version, help, init, check, run, and example checks passed.
- Workflow checker passed for `ci.yml`, `distribution.yml`, and `rust.yml`, including SHA pinning and checkout credential disabling.
- SBOM production identities and archive digests agreed.

## 6. Dependency advisory scan

The following commands passed serially with `cargo-audit 0.22.1` in an isolated Cargo home:

```sh
cargo audit --file Cargo.lock
cargo audit --file fuzz/Cargo.lock
```

**Result: PASS.** Both scans loaded the advisory database and reported zero findings (exit code 0).

## 7. Benchmark

The corrected benchmark command completed successfully:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
LD_LIBRARY_PATH=/tmp/mn-python313/usr/lib:/tmp/mn-openvino-2025.4.0/root/openvino/libs \
/tmp/mn-openvino-venv313/bin/python scripts/phase8_benchmark.py \
> /tmp/mn-c01-phase8-benchmark.json
```

Detailed results are in `C01_BASELINE_BENCHMARKS.md`. The `/tmp` JSON is an execution artifact and is not committed.

## 8. Historical non-execution boundaries

Hosted GitHub Actions, Windows/macOS runtime execution, physical GPU/NPU execution, signature generation, and release publication were not used to manufacture local PASS evidence. Local `cargo check --workspace --locked` passed for `aarch64-unknown-linux-gnu`, `wasm32-wasip1`, `x86_64-pc-windows-gnu`, `x86_64-apple-darwin`, and `aarch64-apple-darwin`; these are cross-target compile checks, not runtime or hosted qualification. Signing and hosted release gates remain separate.

## 9. Baseline conclusion

The default source and test baseline is healthy on the observed local target. Optional native backends are reproducible only when their external dependencies are explicitly installed and selected. The historical C01 baseline is suitable for planning C02, but it is not a v1.0 release qualification. Current remediation code has not converted the historical optional-backend evidence into a current SDK-backed PASS.
