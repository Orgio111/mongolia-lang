# Security test matrix

Date: 2026-12-12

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
| SBOM identity | `scripts/release/inventory.py`, `check_sbom.py` | PASS | 28 registry identities, 23 production packages, 39 notices |
| Miri | `cargo +nightly miri test -p mn-core --lib` | PASS | 50 passed, 3 ignored; Rust code only |
| AddressSanitizer | nightly `mn-core` stress test | PASS | 3 tests; local Linux |
| Fuzz targets | `cargo +nightly fuzz run`, 5,000 runs each | PASS | lexer, parser, runtime, bytecode, project; no crash found in bounded runs |
| Fuzz workspace compile | `cargo +nightly check --manifest-path fuzz/Cargo.toml --locked` | PASS | Harness compilation |
| Workflow static policy | `scripts/security/check_workflows.py` | PASS | SHA pins, permissions, checkout credentials |
| Native environment preflight | `scripts/security/check_native_environment.py` with current external SDK/tool paths | PASS | OpenVINO 2025.4.0 wheel-extracted header/core/C libraries and LLVM/MLIR 19.1.7 tools available; preflight only |
| OpenVINO SDK boundary | `cargo test --locked -p mn-backend-openvino --features sdk -- --nocapture` | PASS | C09: 13 passed, 1 fixture-gated live test ignored; exact external SDK path used. |
| OpenVINO live CPU/cancellation qualification | `live_session_cache_load_failure_recovery_and_cancellation` | PASS, bounded | Separate run with external `/tmp/mn-openvino-live/add.xml` and `heavy.xml` fixtures passed CPU inference, cache/session reuse, eight concurrent requests, bad-cache recovery, and cooperative cancellation; fixtures are not committed. |
| OpenVINO Python conformance | `PYTHONPATH=... .openvino-venv/bin/python tools/openvino/conformance.py target/release/mn-infer` | PASS | Isolated NumPy/ONNX environment plus external OpenVINO 2025.4.0 wheel; static, dynamic, and INT8 synthetic fixtures matched ONNX reference values. |
| OpenVINO physical GPU inference | `mn-infer ... GPU`, `GPU.0`, `GPU.1` | PASS, bounded | Add inference passed on Intel UHD `GPU.0` and NVIDIA RTX 4050 `GPU.1`; generic `GPU` alias resolved to `GPU.0`. No NPU or broad workload claim. |
| OpenVINO host concurrency hardening | C09 runtime unit tests, all-features workspace test/Clippy, direct C11 bridge compile | PASS | Admission before worker creation, one deadline budget, cancellation-aware locks, native monotonic timeout, cancel-and-drain cleanup, and device alias validation; local Linux x86-64 only |
| Physical CUDA | `nvidia-smi`; NVRTC/PTX; `mn run ... --backend cuda`; `compute-sanitizer` | PASS, bounded | RTX 4050 Laptop GPU, driver 620.85.02, CUDA 13.5.79, `compute_89`; f64 workloads and sanitizer matmul/sum only |
| MLIR upstream conformance | `phase16_mlir.py`, `phase17_native.py`, `phase18_kernel_check.py`, ignored differential test | PASS | 23 modules; 27 × 4 cases; 3,322 cases per lane; differential 1 passed; bounded Linux x86-64 CPU only |
| Distributed OpenVINO service | repository inspection | NOT IMPLEMENTED / NOT APPLICABLE | No service API, worker protocol, retry/cancellation propagation, or multi-node cache exists |
| Cross-platform release | distribution matrix | BLOCKED / NOT EXECUTED | Local target inputs exist, but hosted target runtime/archive execution was not run |
| Artifact signature | `sign.sh` / `verify_provenance.py` | NOT EXECUTED | No authorized signing key/signature supplied; metadata now records source commit and optional hosted identity |
| Hosted CI | GitHub Actions | NOT EXECUTED | No hosted run evidence in this qualification |

## Gate

`RELEASE GATE: HOLD`.

Open blockers: authorized artifact signature/provenance, hosted CI, Intel NPU execution, distributed service qualification, and cross-platform release execution. Bounded physical CUDA and OpenVINO CPU/GPU checks, including the external-fixture live cancellation/session/cache run, pass within documented workloads. Current local advisory, backend, and MLIR checks do not close signing, hosted, distributed, or release gates.
