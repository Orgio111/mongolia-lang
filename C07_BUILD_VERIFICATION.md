# C07 Build Verification — Bounded Native Compiler

**Status date:** 2026-12-12
**Phase:** C07-R1
**Source verification baseline:** `d33bccdd1bbb13085d8e2795e3b03a4cd760baaa`
**Branch:** `security-remediation-20261209`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Environment

- Rust/Cargo: `1.100.0`
- LLVM/MLIR tools: `19.1.7`
- External tools: `/home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin`
- C compiler/linker: host `cc` and GNU linker driver
- Native tool variables:

```text
MN_MLIR_TOOLS=/home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin
MN_MLIR_OPT=/home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin/mlir-opt
```

The first direct Cargo attempt inherited a user-global wrapper and nightly-only flags and failed before compilation. All results below used an isolated Cargo environment with `RUSTC_WRAPPER=`, `CARGO_BUILD_RUSTC_WRAPPER=`, and `RUSTFLAGS=` cleared. The environment failure was not a source failure.

## Commands and results

| Command | Result | Evidence |
|---|---|---|
| `cargo build --locked --release -p mn-cli --features mlir` | `PASS` | Feature-enabled release CLI built with Rust 1.100.0. |
| `cargo test --locked -p mn-core --features mlir -- --nocapture` | `PASS` | MLIR-enabled core unit/integration/doc tests passed. |
| `cargo test --locked -p mn-cli --features mlir -- --nocapture` | `PASS` | Native parser, CLI, project, and artifact lifecycle tests passed. |
| `cargo clippy --locked -p mn-cli --features mlir --all-targets -- -D warnings` | `PASS` | No warnings. |
| `python3 scripts/phase16_mlir.py target/release/mn $MN_MLIR_TOOLS` | `PASS` | 23 deterministic modules, conversion, CPU runner differential, negative cases, tool/version checks, and source locations. |
| `python3 scripts/phase17_native.py target/release/mn $MN_MLIR_TOOLS --all-levels` | `PASS` | 27 cases × O0/O1/O2/O3 matched MNVM status/stdout/stderr; ABI, ELF, cleanup, collision, installation, tool override, CFG rejection, and `/dev/full` stdout failure checks passed. |
| `cargo metadata --locked` | `PASS` | Locked workspace metadata. |
| `cargo check --workspace --locked` | `PASS` | Default workspace check. |
| `cargo build --workspace --locked` | `PASS` | Default debug build. |
| `cargo build --workspace --release --locked` | `PASS` | Default release build. |
| `cargo test --workspace --locked` | `PASS` | Default workspace tests. |
| `cargo test --workspace --release --locked` | `PASS` | Default release tests. |
| `cargo fmt --all -- --check` | `PASS` | Rust formatting. |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | `PASS` | Default strict Clippy. |
| `python3 scripts/verify.py` | `PASS` | English/Mongolian `.mn` examples and project examples. |
| `python3 -m compileall -q scripts tools` | `PASS` | Python verification scripts compile. |
| `git diff --check` | `PASS` | No whitespace errors. |

## Implemented C07 remediations

- `crates/mn-core/src/engine/machine/mlir/ops.rs` now returns a source-spanned `E_MLIR` for a local read crossing an MLIR CFG block boundary. The bounded backend still rejects this form rather than pretending to transport a value that it cannot represent.
- `crates/mn-cli/src/native/mod.rs` now honors a canonicalized `MN_MLIR_OPT` path for native builds and validates LLVM/MLIR `19.1.7` before invoking it. The override takes precedence over `MN_MLIR_TOOLS` only for `mlir-opt`.
- `crates/mn-cli/src/native/runtime.rs` preserves the actual stdout write error while retaining a separate bounded allocation/output-buffer failure message.
- `scripts/phase16_mlir.py` and `scripts/phase17_native.py` include regression coverage for all three behaviors.
- `MIR_TO_MLIR_LOWERING.md`, `LINKER_INTEGRATION.md`, and `MLIR_TOOLCHAIN_MATRIX.md` describe the corrected contracts.

## Qualification boundary

This is a local Linux x86-64 qualification of the bounded native subset. It does not qualify Windows, macOS, AArch64, WASM, physical Intel GPU/NPU, hosted GitHub Actions runtime, artifact signing/provenance, general native language coverage, or a public stable ABI. The release gate therefore remains:

```text
RELEASE GATE: HOLD
```
