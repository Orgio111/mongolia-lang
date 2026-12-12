# Mongolia-lang current security remediation

Date: 2026-12-11

Scope: current local remediation branch, with prior `main` commit `0449c0da53a9318f18229f0dc28f11f0fdcdbb0d` as baseline. Historical audit statements are not treated as current evidence unless rechecked.

## Status

Release gate: **HOLD**.

The local default workspace, `.mn` conformance checks, root/fuzz advisory scans, Miri, ASan stress, bounded fuzzing, LSP protocol regression, workflow policy, SBOM checks, OpenVINO native conformance, and MLIR native conformance pass within stated boundaries. Pinned Rust 1.100.0 debug/release tests and strict Clippy also pass. Public release remains blocked by unsigned artifacts, missing hosted provenance, unexecuted target runtime qualification, and intentionally skipped hosted CI. The previously observed yanked `serde` versions remain updated to `1.0.230`; `serde_json` was updated from advisory-affected `1.0.145` to `1.0.157`.

## Fixed and verified in this change

| Area | Change | Evidence |
|---|---|---|
| SBOM identity | Regenerated production SBOM and dependency inventory from both locked workspaces. Added current package/license policy and third-party notices. | `scripts/release/inventory.py`; `scripts/release/check_sbom.py` passed: 28 registry identities, 23 production packages, 39 notices. |
| LSP framing | Replaced `lsp-server::Connection::stdio()` transport with bounded local framing. `Content-Length` is checked before allocation; headers and frames have caps. Reader/writer queues are bounded. | `crates/mn-lsp/src/main.rs`; `cargo test -p mn-lsp --locked`: 4 passed. |
| LSP regression | Added oversized-frame and valid-frame parser tests. | `rejects_oversized_frame_before_allocation`, `reads_valid_frame`. |
| MLIR CI | Default workspace test/clippy no longer enable optional OpenVINO SDK through `--all-features`; explicit MLIR build remains. | `.github/workflows/ci.yml`. |
| Native qualification | Qualified OpenVINO 2025.4.0 C SDK and LLVM/MLIR 19.1.7 locally on x86_64 Linux. | `tools/openvino/conformance.py`; `scripts/phase16_mlir.py`; `scripts/phase17_native.py`; `scripts/phase18_kernel_check.py`. |
| Distribution trigger | Trigger pattern now includes current `v0.4.0-dev.*` development releases. `version.py` still requires exact tag identity. | `.github/workflows/distribution.yml`, `scripts/release/version.py`. |
| Legacy CI | Pinned checkout, disabled persisted credentials, set read-only permissions, and enabled locked workspace build/test. | `.github/workflows/rust.yml`. |

## Historical and current findings

- Historical Cargo manifest/lock conflict markers are absent from current tracked files. Current source has no unmerged index entries or conflict markers. This does not make old commits clean.
- Historical CI startup failures were checked against GitHub annotations. The latest observed jobs were blocked before steps because the account had a billing lock. No hosted pass is claimed.
- Current SBOM omission was reproduced before regeneration and is fixed locally. The committed SBOM now matches `Cargo.lock` identities and SHA-256 checksums.
- The initial verification reported yanked `serde`, `serde_core`, and `serde_derive` `1.0.229` packages. Cargo updated the lockfile to `1.0.230`; the current locked dependency tree has no `1.0.229` reference, and the local inventory was regenerated. No blind lockfile rewrite was made.
- `lsp-server` `0.7.9` parsed untrusted `Content-Length` into an unchecked `Vec` resize. The production `mn-lsp` path no longer calls that stdio parser. The local cap is 8 MiB per frame, 8 KiB total headers, and 4 KiB per header line. This is an availability hardening measure, not a remote-code-execution claim.
- Signing and hosted provenance remain open. Existing signing script is not invoked by distribution workflow and no release key was used here.
- `serde_json 1.0.145` was found by `cargo-audit` with three advisories and updated to `1.0.157`; both root and fuzz lockfile advisory scans now return zero findings.
- Five fuzz targets completed bounded 5,000-run campaigns without a crash artifact. This is bounded local evidence, not exhaustive fuzz qualification.
- Miri completed `mn-core` library tests: 50 passed, 3 ignored. ASan stress completed 3 tests.
- Process-level LSP protocol regression passed for UTF-8, UTF-16, diagnostics, formatting, and shutdown.
- Native/OpenVINO boundary tests and MLIR execution passed on local x86_64 Linux. OpenVINO SDK preflight found CPU/GPU devices and four backend tests passed; historical Python conformance is retained as dated evidence. `MAX_CONCURRENT_REQUESTS = 4` bounds in-process adapter requests and its regression test passes. The bounded live CPU qualification also covers cancellation, persistent same-process sessions/cache reuse, eight concurrent callers, and bad-cache recovery. Broad physical Intel GPU workload qualification, physical Intel NPU numerical execution, cross-process/production cache semantics, and distributed service qualification remain out of scope.

## Validation

Executed with pinned Rust `1.100.0`, isolated HOME/Cargo configuration, empty `RUSTC_WRAPPER`, and writable Cargo cache where needed:

- `cargo fmt --all -- --check`
- `cargo test --workspace --locked` -> passed
- `cargo test -p mn-lsp --locked` -> 4 passed
- `cargo +nightly miri test -p mn-core --lib` -> 50 passed, 3 ignored
- Nightly ASan `mn-core` stress test -> 3 passed
- Five `cargo +nightly fuzz run` targets -> 5,000 runs each, no crash artifact
- `cargo-audit 0.22.1` on `Cargo.lock` and `fuzz/Cargo.lock` -> 0 advisories (both exit 0)
- `python3 scripts/phase22_protocol.py target/debug/mn-lsp` -> passed
- `python3 scripts/security/check_workflows.py` -> passed
- Historical command used `/tmp/mn-openvino-2025.4.0/runtime`. Current extracted wheel layout is `/tmp/mn-openvino-2025.4.0/openvino` with libraries under `libs`; current native preflight uses that layout. `MN_MLIR_TOOLS=/home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin python3 scripts/security/check_native_environment.py` -> PASS (dependency preflight only).
- `cargo check -p mn-lsp --offline`
- `scripts/release/inventory.py` -> 28 registry hashes/licenses, 23 production packages, 39 notices
- `scripts/release/check_sbom.py` -> production identities and archive digests agree
- `scripts/verify.py` -> workspace build, tests, formatting, clippy, and all current `.mn` examples passed
- `scripts/verify_install.py` -> installed CLI checks and all current `.mn` examples passed
- `cargo tree --workspace --locked --offline` -> current locked dependency tree has no `serde 1.0.229` reference
- JSON parsing for generated release inventories passed
- `tools/openvino/conformance.py target/release/mn-infer` -> PASS; OpenVINO 2025.4.0, ONNX 1.19.1, NumPy 2.2.6; CPU/GPU enumerated
- `scripts/phase16_mlir.py target/release/mn /home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin` -> PASS; 23 deterministic modules
- `scripts/phase17_native.py target/release/mn /home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin --all-levels` -> PASS; 27 cases x 4 profiles
- `scripts/phase18_kernel_check.py` -> PASS; 3,322 shape/input cases per optimization/dispatch lane
- `cargo test --locked -p mn-core --features mlir mlir_cfg_runner_differential -- --ignored` -> 1 passed
- `git diff --check` passed

Hosted CI, signing/provenance, physical GPU/NPU, and target runtime release qualification remain separate gates and must not be inferred from this report. Local pinned compile checks pass for AArch64 Linux, WASI, Windows GNU, and macOS x86_64/AArch64; native OpenVINO and MLIR execution evidence covers local x86_64 Linux only. See `SECURITY_TEST_MATRIX.md`, `REMEDIATION_MATRIX.md`, `RELEASE_QUALIFICATION.md`, and `FINDINGS_REGISTER.json`.

## Release recommendation

**HOLD** until authorized artifact signing/provenance, hosted CI evidence, and cross-platform qualification are collected. Hosted billing/CI rerun was intentionally skipped by user request.
