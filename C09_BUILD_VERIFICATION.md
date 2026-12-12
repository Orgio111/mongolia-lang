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
| `cargo test --locked -p mn-backend-openvino --features sdk -- --nocapture` | `PASS` | 11 passed, 0 failed, 1 ignored. The ignored test requires caller-supplied live model fixtures. |
| `cargo clippy --locked -p mn-backend-openvino --features sdk --all-targets -- -D warnings` | `PASS` | No warnings. |
| Direct `cc -std=c11 -Wall -Wextra -Werror -fPIC -O2` bridge compile | `PASS` | `bridge.c` compiled against the OpenVINO 2025.4.0 headers. |
| `cargo test --workspace --all-features --locked` | `PASS` | No failures; OpenVINO focused tests retained 11 passed and 1 ignored. |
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

- `cargo-audit`: `cargo-audit` is not installed in the current environment; the existing repository baseline contains prior standalone scan evidence, but C09 does not claim a new advisory scan.
- `tools/openvino/conformance.py`: `BLOCKED`; Python modules `numpy`, `onnx`, and `openvino` are unavailable. No model fixture was silently substituted.
- Ignored live OpenVINO test: `NOT_EXECUTED` in this run; `MN_OV_LIVE_MODEL`, shape/input fixtures, and cancellation model fixtures were not supplied.
- Physical Intel GPU/NPU: `NOT QUALIFIED`.
- Hosted CI, cross-platform runtime, distributed service, signing, and hosted provenance: `NOT_EXECUTED` or `NOT APPLICABLE` as recorded in the current-status indexes.

## Scope decision

C09 is a bounded local host-runtime hardening result. It is not evidence for source-level async/concurrency semantics, hard native cancellation, physical device execution, distributed service behavior, or a v1.0 release.
