# Security test matrix

Date: 2026-12-10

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
| Advisory scan | `cargo-audit 0.22.1` on both lockfiles | PASS | 0 advisories after `serde_json 1.0.157` update |
| SBOM identity | `scripts/release/inventory.py`, `check_sbom.py` | PASS | 28 registry identities, 23 production packages, 38 notices |
| Miri | `cargo +nightly miri test -p mn-core --lib` | PASS | 50 passed, 3 ignored; Rust code only |
| AddressSanitizer | nightly `mn-core` stress test | PASS | 3 tests; local Linux |
| Fuzz targets | `cargo +nightly fuzz run`, 5,000 runs each | PASS | lexer, parser, runtime, bytecode, project; no crash found in bounded runs |
| Fuzz workspace compile | `cargo +nightly check --manifest-path fuzz/Cargo.toml --locked` | PASS | Harness compilation |
| Workflow static policy | `scripts/security/check_workflows.py` | PASS | SHA pins, permissions, checkout credentials |
| Native environment | `scripts/security/check_native_environment.py` | BLOCKED | OpenVINO SDK and MLIR tools absent |
| OpenVINO FFI execution | OpenVINO SDK test suite | BLOCKED | `OPENVINO_ROOT` unavailable |
| MLIR upstream conformance | `phase16_mlir.py`, `phase17_native.py` | NOT EXECUTED | `mlir-opt` unavailable |
| Cross-platform release | distribution matrix | NOT EXECUTED | Only x86_64 Linux target installed locally |
| Artifact signature | `sign.sh` / `verify_provenance.py` | NOT EXECUTED | No authorized signing key/signature supplied |
| Hosted CI | GitHub Actions | NOT EXECUTED | User requested skip; historical billing lock remains |

## Gate

`RELEASE GATE: HOLD`.

Open blockers: authorized artifact signature/provenance, hosted CI evidence, OpenVINO/native qualification, MLIR qualification, and cross-platform release execution.
