# C14 Build Verification - Bounded Hybrid Execution

**Verification date:** 2026-12-13 UTC
**Repository:** `Orgio111/mongolia-lang`
**Branch:** `security-remediation-20261209`
**Source baseline before C14 evidence:** `e4317382f6de0d3ed977e97e423e6f0057152295`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Toolchain:** Rust `1.100.0` from `rust-toolchain.toml`
**Cargo environment:** `HOME=/home/arajim`, `CARGO_HOME=/tmp/mn-cargo`, isolated target directories, empty `RUSTFLAGS` and `RUSTC_WRAPPER`
**Release gate:** `HOLD`

C14 qualifies the existing hybrid execution baseline. It does **not** implement or claim an executable JIT.

## Commands and results

| Command/check | Result | Evidence and boundary |
|---|---|---|
| `cargo metadata --locked` | `PASS` | Five-package workspace resolved with the locked dependency graph. |
| `cargo build --workspace --locked` | `PASS` | Debug workspace build completed. |
| `cargo build --workspace --release --locked` | `PASS` | Release workspace build completed. |
| `cargo test --workspace --locked` | `PASS` | Workspace debug tests and doc tests completed without failures. |
| `cargo test --workspace --release --locked` | `PASS` | Workspace release tests completed without failures. |
| `cargo fmt --all -- --check` | `PASS` | No formatting changes required. |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | `PASS` | No warnings. |
| `python3 scripts/phase12_diff.py /tmp/mn-target-c14/release/mn` | `PASS` | 29 inputs, 116 source-mode comparisons, and 96 compiled MNBC images passed. |
| `python3 scripts/phase13_project_conformance.py /tmp/mn-target-c14/release/mn` | `PASS` | Five project fixtures passed in both diagnostic languages. |
| `python3 scripts/c14_hybrid_conformance.py ...` | `PASS` | 13 recorded cases passed across interpreter, optimized VM, unoptimized VM, and MNBC; stable error-code parity was checked for runtime failures. |
| `cargo build --locked --release -p mn-cli --features mlir` | `PASS` | Feature-enabled release CLI built for the optional native lane. |
| C14 native scalar/tensor lane | `PASS` | Native output/status matched MNVM for the recorded scalar and rank-2 tensor fixtures. |
| `python3 scripts/phase16_mlir.py ...` | `PASS` | 23 deterministic modules verified, converted, and executed against MNVM; negative/tool/location checks passed. |
| `python3 scripts/phase17_native.py ... --all-levels` | `PASS` | 27 cases × 4 profiles matched MNVM status/stdout/stderr; ELF/DWARF/dependency/symbol/installation/failure/cleanup/ABI checks passed. |
| `python3 -m py_compile scripts/c14_hybrid_conformance.py` | `PASS` | New C14 harness compiled. |
| `python3 -m json.tool verification/c14/C14_HYBRID_CONFORMANCE.json` | `PASS` | C14 evidence is valid JSON. |
| `git diff --check` | `PASS` | No whitespace errors. |

## Hybrid contract qualified

For the recorded supported fixtures, the following paths agreed:

1. reference interpreter;
2. optimized MNVM;
3. unoptimized MNVM;
4. verified MNBC execution.

The fixtures cover English and Mongolian syntax, scalar arithmetic, `if/else`, recursion, rank-2 matrix multiplication, a runtime division-by-zero error, and a compile-time shape error. Successful paths require matching status, stdout, and stderr. Runtime failures require matching status, stdout, and stable diagnostic error code; MNBC may render a bytecode frame span instead of the source diagnostic layout.

The machine-readable record is `verification/c14/C14_HYBRID_CONFORMANCE.json`.

## Native AOT boundary

The optional Linux x86-64 MLIR/native lane was run with the external LLVM/MLIR 19.1.7 tools at:

```text
/home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin
```

The tools remain external prerequisites and are not repository binaries. C14 rechecked only the already supported bounded native subset. It does not add native support for general ownership, closures, broad composite values, cross-platform targets, or JIT execution.

## JIT status

No executable JIT, Cranelift backend, tiered compiler, hot-function detector, OSR path, deoptimizer, runtime code cache, or executable-memory transition path exists in this baseline. `JIT_ARCHITECTURE.md` records the deferred contract and future acceptance gates. `runtime.jit_hybrid` remains `DEFERRED_BY_DESIGN`.

## Not claimed

- JIT or tiered compilation performance.
- Cranelift/LLVM JIT integration.
- W^X or executable-memory qualification for a JIT.
- Hot-code detection, OSR, deoptimization, or persistent JIT cache.
- Hosted GitHub Actions runtime.
- Windows/macOS/AArch64/WASM runtime qualification.
- Intel NPU or distributed OpenVINO service behavior.
- Artifact signing or hosted provenance.
- Release readiness.

## Decision

The bounded hybrid execution baseline and optional native AOT regression lanes pass on the recorded Linux host. C14 does not change the release decision:

```text
RELEASE GATE: HOLD
```
