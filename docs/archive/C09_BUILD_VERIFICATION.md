# C09 Build Verification — Bounded OpenVINO Host Concurrency

**Status date:** 2026-12-12
**Phase:** C09-R1
**Verification baseline before C09:** `4ef3433de67afb0fb9621398b16f26b061be315e`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Environment

- Rust/Cargo: `1.100.0`
- Native compiler: GCC `16.2.1` (`cc`)
- OpenVINO SDK: `2025.4.0`, external path `/tmp/mn-openvino-2025.4.0/openvino`
- LLVM/MLIR tools: `19.1.7`, external path `/home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin`
- Cargo validation used an isolated `CARGO_HOME`; user-global wrapper/nightly flags were cleared.

## Focused results

| Command or check | Result | Evidence / boundary |
|---|---|---|
| `cargo fmt --all -- --check` | `PASS` | Current workspace. |
| `cargo check --locked -p mn-backend-openvino --features sdk` | `PASS` | OpenVINO SDK-backed Rust/C build. |
| `cargo test --locked -p mn-backend-openvino --features sdk -- --nocapture` | `PASS` | 13 passed, 0 failed, 1 ignored in the default run; the ignored live test also passed separately with external Add/heavy XML fixtures. |
| `cargo clippy --locked -p mn-backend-openvino --features sdk --all-targets -- -D warnings` | `PASS` | No warnings. |
| `tools/openvino/conformance.py target/release/mn-infer` | `PASS` | Local Python 3.14 environment with NumPy/ONNX and extracted OpenVINO 2025.4.0 wheel; static, dynamic, and INT8 synthetic fixtures matched ONNX reference values. |
| Generic `GPU` live Add inference | `PASS, bounded` | OpenVINO resolved `GPU` to enumerated `GPU.0`; direct `GPU.0` Intel UHD iGPU and `GPU.1` NVIDIA RTX 4050 dGPU Add inference returned `[1, 4] [2.0, 4.0, 6.0, 8.0]`. |
| Direct `cc -std=c11 -Wall -Wextra -Werror -fPIC -O2` bridge compile | `PASS` | `bridge.c` compiled against the OpenVINO 2025.4.0 headers. |
| `cargo test --workspace --all-features --locked` | `PASS` | No failures; OpenVINO focused tests retained 13 passed and 1 ignored. |
| `cargo clippy --workspace --all-targets --all-features --locked -- -D warnings` | `PASS` | No warnings. |

## Workspace regression results

The following completed successfully in the isolated pinned environment:

- `cargo metadata --locked`
- `cargo check --workspace --locked`
- `cargo build --workspace --locked`
- `cargo build --workspace --release --locked`
- `cargo test --workspace --locked`
- `cargo test --workspace --release --locked`
- `cargo fmt --all -- --check`
- `cargo clippy --workspace --all-targets --locked -- -D warnings`
- `python3 -m compileall -q scripts tools`
- `python3 scripts/security/check_workflows.py`
- `python3 scripts/release/check_sbom.py`
- `git diff --check`

The project diagnostics for `crates/mn-backend-openvino/src/runtime.rs` and `crates/mn-backend-openvino/bridge.c` were clean after the changes.

## Not executed or blocked

- `cargo-audit 0.22.1`: `PASS`; root `Cargo.lock` and `fuzz/Cargo.lock` scans loaded 1,641 advisories and reported zero findings.
- `tools/openvino/conformance.py`: `PASS`; local isolated Python environment ran static, dynamic, and INT8 synthetic fixtures against ONNX reference values.
- Live OpenVINO stress/cancellation test: `PASS, bounded` when run with external `/tmp/mn-openvino-live/add.xml` and `heavy.xml` fixtures; CPU inference, cache/session reuse, eight concurrent requests, bad-cache recovery, and cooperative cancellation passed. Fixtures are not committed.
- OpenVINO physical GPU: `PASS, bounded`; local `GPU.0` Intel UHD iGPU and `GPU.1` NVIDIA RTX 4050 dGPU Add inference passed. This does not qualify all models, device loss, NPU, or production load.
- Intel NPU: `NOT QUALIFIED`; no NPU hardware/plugin evidence.
- Hosted CI, cross-platform runtime, distributed service, signing, and hosted provenance: `NOT_EXECUTED` or `NOT APPLICABLE` as recorded in the current-status indexes.

## Scope decision

C09 is a bounded local host-runtime hardening result. It is not evidence for source-level async/concurrency semantics, hard native cancellation, physical device execution, distributed service behavior, or a v1.0 release.
