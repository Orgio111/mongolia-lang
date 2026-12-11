# C01 Build Verification

**Verification baseline HEAD:** `6d900212632096c6d5134ef5f5fce5fd30c4d76e`
**Branch:** `security-remediation-20261209`
**Date:** 2026-12-11
**Environment:** Linux x86-64, CachyOS, glibc 2.44, pinned Rust `1.100.0` (`rustc 1.100.0`, `cargo 1.100.0`); commands used isolated HOME/Cargo config to avoid user-global nightly-only flags

## Current remediation status

Current local verification was rerun against the C02–C04 source and the external toolchains supplied through environment variables. Toolchain preflight is distinct from workload and hardware qualification.

| Current check or prerequisite | Status | Evidence / limit |
|---|---|---|
| Default workspace metadata/build/test | PASS | Clean Cargo environment on local Linux x86-64 |
| Formatting and strict Clippy | PASS | Current remediation validation |
| OpenVINO SDK-backed build/test | PASS | OpenVINO 2025.4 runtime layout; `mn-backend-openvino`: 4 tests passed |
| OpenVINO device discovery | PASS | Local SDK reported CPU and GPU devices; this is not GPU inference qualification |
| MLIR toolchain preflight | PASS | LLVM/MLIR 19.1.7 tools are executable and version-checked |
| MLIR/native bounded qualification | PASS | Phase 16/17/18 and runner differential rerun successfully on Linux x86-64 |
| C bridge editor-stub compile | PASS | `clang -std=c11 -Wall -Wextra -Werror ... bridge.c` without SDK headers |
| Dependency advisory scan | PASS | `cargo-audit 0.22.1`; root and fuzz lockfiles: 0 findings |
| Hosted CI, physical GPU/NPU, signing/provenance | NOT_EXECUTED / NOT QUALIFIED | Requires hosted runners, physical backend execution, or authorized keys |

The current release recommendation remains `RELEASE GATE: HOLD`.

## Current and historical qualification snapshot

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
| All-features with OpenVINO SDK | PASS | Current OpenVINO 2025.4.0 runtime supplied through `OPENVINO_ROOT` |
| All-features Clippy with SDK | NOT EXECUTED IN THIS PASS | SDK feature tests and preflight were rerun; default strict Clippy was rerun |
| MLIR/native qualification | PASS | Current LLVM/MLIR 19.1.7 bounded Linux CPU scope |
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
env -i \
  HOME=/tmp/mn-clean-home \
  CARGO_HOME=/tmp/mn-clean-cargo \
  RUSTUP_HOME=/home/arajim/.rustup \
  PATH=/home/arajim/.cargo/bin:/usr/bin:/bin \
  CARGO_BUILD_RUSTC_WRAPPER= \
  RUSTFLAGS=-Cdebuginfo=0 \
  OPENVINO_ROOT=/tmp/mn-openvino-2025.4.0/runtime \
  LD_LIBRARY_PATH=/tmp/mn-openvino-2025.4.0/runtime/lib/intel64:/tmp/mn-openvino-2025.4.0/runtime/3rdparty/tbb/lib \
  cargo test --locked -p mn-backend-openvino --features sdk
```

**Result: PASS.** Four SDK-backed/unit boundary tests passed. The native environment checker also found the required header, C library, core library, and CPU/GPU device enumeration. This does not qualify physical GPU inference, NPU execution, cancellation under live inference, distributed service semantics, or persistent/cache concurrency under production load.

## 4. MLIR/native evidence

The current optional toolchain reports LLVM/MLIR `19.1.7` from `/home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin`. Current qualification commands were:

```sh
cargo build --locked --release -p mn-cli --features mlir
python3 scripts/phase16_mlir.py target/release/mn /home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin
python3 scripts/phase17_native.py target/release/mn /home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin --all-levels
python3 scripts/phase18_kernel_check.py
```

And the ignored runner differential was executed with its explicit runner environment:

```sh
rustc --edition=2021 --crate-type=cdylib -O \
  tools/mlir/runner.rs -o target/libmn16_runner.so

MN_MLIR_TOOLS=/home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin \
MN_MLIR_RUNNER_LIB=/tmp/mn16_runner.so \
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

The following commands passed serially with standalone `cargo-audit 0.22.1` in an isolated Cargo home:

```sh
/tmp/mn-audit-root/bin/cargo-audit audit --file Cargo.lock
/tmp/mn-audit-root/bin/cargo-audit audit --file fuzz/Cargo.lock
```

**Result: PASS.** Both scans loaded 1,641 RustSec advisories, scanned 23 and 16 dependencies respectively, and reported zero findings (exit code 0).

## 7. Benchmark

The corrected benchmark command completed successfully:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
LD_LIBRARY_PATH=/tmp/mn-python313/usr/lib:/tmp/mn-openvino-2025.4.0/runtime/lib/intel64:/tmp/mn-openvino-2025.4.0/runtime/3rdparty/tbb/lib \
/tmp/mn-openvino-venv313/bin/python scripts/phase8_benchmark.py \
> /tmp/mn-c01-phase8-benchmark.json
```

Detailed results are in `C01_BASELINE_BENCHMARKS.md`. The `/tmp` JSON is an execution artifact and is not committed.

## 8. Historical non-execution boundaries

Hosted GitHub Actions, Windows/macOS runtime execution, physical GPU/NPU execution, signature generation, and release publication were not used to manufacture local PASS evidence. Local `cargo check --workspace --locked` passed for `aarch64-unknown-linux-gnu`, `wasm32-wasip1`, `x86_64-pc-windows-gnu`, `x86_64-apple-darwin`, and `aarch64-apple-darwin`; these are cross-target compile checks, not runtime or hosted qualification. Signing and hosted release gates remain separate.

## 9. Baseline conclusion

The default source and test baseline is healthy on the observed local target. Optional native backends are reproducible when their externally supplied dependencies are explicitly installed and selected. C02–C04 are committed bounded development phases and their regression suites pass. Current evidence still does not qualify hosted CI, cross-platform runtime behavior, physical GPU/NPU execution, signed provenance, or a v1.0 release.
