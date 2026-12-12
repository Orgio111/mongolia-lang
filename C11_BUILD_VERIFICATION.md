# C11 Build Verification — Bounded Tensor System

**Verification date:** 2026-12-13 UTC
**Repository:** `Orgio111/mongolia-lang`
**Branch:** `security-remediation-20261209`
**Source baseline before evidence commit:** `23bcb004bef2977bf9847fbb5c92a80433e3bbaf`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

C11 verifies the existing static rank-2 CPU `f64` tensor contract. It does not claim implementation of the broader tensor features listed in the universal compiler roadmap.

## Environment

| Component | Value |
|---|---|
| Rust/Cargo | `1.100.0` from `rust-toolchain.toml` |
| Cargo isolation | `HOME=/home/arajim`, `CARGO_HOME=/tmp/mn-cargo`, `CARGO_TARGET_DIR=/tmp/mn-target-c11`, empty `RUSTFLAGS` and `RUSTC_WRAPPER` |
| Host | Linux x86-64 |
| Source status before changes | clean at `23bcb004bef2977bf9847fbb5c92a80433e3bbaf` |

The isolated Cargo environment is required because the user-global Cargo configuration injects unrelated nightly flags and a wrapper. This is an environment workaround, not a repository source change.

## Commands and results

| Command | Result | Evidence |
|---|---|---|
| `cargo test --locked -p mn-core --test c11 -- --nocapture` | `PASS` | 8 passed, 0 failed. |
| `cargo test --workspace --locked` | `PASS` | Workspace tests completed with no failures; C11 8/8 passed. |
| `cargo test --workspace --release --locked` | `PASS` | Release workspace tests completed with no failures; C11 8/8 passed. |
| `cargo fmt --all -- --check` | `PASS` | No formatting changes required. |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | `PASS` | No warnings. |
| `cargo build --locked -p mn-cli` | `PASS` | Debug CLI build completed. |
| `cargo build --locked --release -p mn-cli` | `PASS` | Release CLI build completed. |

## C11 regression coverage

`crates/mn-core/tests/c11.rs` covers:

- English and Mongolian elementwise tensor arithmetic.
- Rectangular matrix multiplication.
- `std::tensor::transpose` and `std::tensor::sum`.
- Exact static `Tensor<f64,[M,N]>` annotations and independent reads.
- Reference-runtime, optimized-MNVM, unoptimized-MNVM, and MNBC encode/decode parity.
- Incompatible matmul inner dimensions (`E_SHAPE`).
- Ragged tensor literals (`E_SHAPE`).
- Integer tensor cells and annotation/type mismatches (`E_TYPE`).
- Invalid externally assembled zero, over-limit, and overflowing tensor types (`E_SHAPE`/`E_LIMIT`).
- Dynamic and N-dimensional source syntax rejection.
- C05 tensor move and MNBC v6 compatibility.

## Supported scope confirmed

The checks confirm the `SPEC.md` rules for positive static rank-2 CPU `f64` tensors, exact elementwise shape equality, checked matmul contraction/output limits, row-major execution, and controlled diagnostics before execution.

The tests do not change or claim:

- N-dimensional, dynamic, or symbolic source tensor support.
- Views, strides, broadcasting, device memory, or general tensor dtypes.
- Physical GPU/NPU qualification.
- OpenVINO production service behavior.
- Hosted GitHub Actions runtime evidence.
- Windows/macOS/AArch64/WASM runtime qualification.
- Artifact signing or provenance.

## Release decision

C11 is accepted as a bounded development-phase qualification. The project remains unsuitable for a v1.0 release recommendation because hosted CI, cross-platform runtime, Intel NPU, signing/provenance, broader backend, and other documented release gates remain open.

```text
RELEASE GATE: HOLD
```
