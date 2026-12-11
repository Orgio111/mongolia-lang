# Security test matrix

Date: 2026-12-11

Status values are evidence states, not forecasts. `PASS` means command executed and returned success.

| Area | Command or evidence | Status | Scope / limit |
|---|---|---|---|
| Workspace build | `cargo build --workspace --locked` | PASS | Local x86_64 Linux |
| Workspace tests | `cargo test --workspace --locked` | PASS | Local x86_64 Linux |
| Formatting | `cargo fmt --all -- --check` | PASS | Current workspace |
| Clippy | `cargo clippy --locked --workspace --all-targets -- -D warnings` | PASS | Current workspace |
| `.mn` conformance | `python3 scripts/verify.py`, `verify_install.py` | PASS | Current examples and installed CLI |
| LSP unit tests | `cargo test -p mn-lsp --locked` | PASS | 4 tests |
| LSP process protocol | `python3 scripts/phase22_protocol.py target/debug/mn-lsp` | PASS | UTF-8, UTF-16, diagnostics, formatting, shutdown |
| Advisory scan | standalone `cargo-audit 0.22.1 audit --file Cargo.lock` and fuzz lockfile | PASS | 1,641 advisories loaded; 23 + 16 dependencies scanned; 0 findings |
| SBOM identity | `scripts/release/inventory.py`, `check_sbom.py` | PASS | 28 registry identities, 23 production packages, 38 notices |
| Miri | `cargo +nightly miri test -p mn-core --lib` | PASS | 50 passed, 3 ignored; Rust code only |
| AddressSanitizer | nightly `mn-core` stress test | PASS | 3 tests; local Linux |
| Fuzz targets | `cargo +nightly fuzz run`, 5,000 runs each | PASS | lexer, parser, runtime, bytecode, project; no crash found in bounded runs |
| Fuzz workspace compile | `cargo +nightly check --manifest-path fuzz/Cargo.toml --locked` | PASS | Harness compilation |
| Workflow static policy | `scripts/security/check_workflows.py` | PASS | SHA pins, permissions, checkout credentials |
| Native environment preflight | `scripts/security/check_native_environment.py` with current external SDK/tool paths | PASS | OpenVINO header/core/C libraries and LLVM/MLIR 19.1.7 tools available; preflight only |
| OpenVINO FFI boundary | `cargo test --locked -p mn-backend-openvino --features sdk` | PASS | 4 tests passed; device discovery CPU/GPU; physical GPU/NPU and service semantics not qualified |
| MLIR upstream conformance | `phase16_mlir.py`, `phase17_native.py`, `phase18_kernel_check.py`, ignored differential test | PASS | 23 modules; 27 × 4 cases; 3,322 cases per lane; differential 1 passed; bounded Linux x86-64 CPU only |
| Cross-platform release | distribution matrix | BLOCKED / NOT EXECUTED | Local target inputs exist, but hosted target runtime/archive execution was not run |
| Artifact signature | `sign.sh` / `verify_provenance.py` | NOT EXECUTED | No authorized signing key/signature supplied |
| Hosted CI | GitHub Actions | NOT EXECUTED | User requested skip; historical billing lock remains |

## Gate

`RELEASE GATE: HOLD`.

Open blockers: authorized artifact signature/provenance, hosted CI, physical GPU/NPU, live OpenVINO cancellation/session/cache/service qualification, and cross-platform release execution. Current local advisory, OpenVINO boundary, and MLIR bounded checks do not close those gates.
