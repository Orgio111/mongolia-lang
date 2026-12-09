# Release qualification

Candidate version: `0.4.0-dev.3`

Current source is a development release. This document records local evidence and does not promote it to `v1.0.0`.

## Required gates

| Gate | Result | Evidence |
|---|---|---|
| Source manifests and lockfiles | PASS | `cargo metadata --locked`; no conflict markers |
| Locked build and tests | PASS | Pinned Rust 1.100.0: debug/release workspace build and test, format, strict Clippy |
| `.mn` language conformance | PASS | `scripts/verify.py`, `verify_install.py`; English/Mongolian aliases retained |
| Dependency advisories | PASS | `cargo-audit 0.22.1` on `Cargo.lock` and `fuzz/Cargo.lock`, serial scans, zero advisories, exit 0 |
| SBOM and license inventory | PASS | `scripts/release/inventory.py`, `check_sbom.py` |
| Fuzzing | PASS | Five targets, 5,000 runs each, no crash artifact |
| Miri | PASS | 50 passed, 3 ignored |
| ASan stress | PASS | 3 tests |
| LSP transport regression | PASS | unit plus `scripts/phase22_protocol.py` |
| Workflow policy | PASS | `scripts/security/check_workflows.py` |
| Native OpenVINO | PASS (bounded) | OpenVINO 2025.4.0 C SDK build, `mn-infer devices` (`CPU`, `GPU`), conformance passed; in-process request cap 4 unit-tested |
| MLIR | PASS | LLVM/MLIR 19.1.7; phase16, phase17 `--all-levels`, phase18 kernel checks, and ignored differential test passed |
| Cross-platform archives | BLOCKED / PARTIAL | Pinned local `cargo check` passed for AArch64 Linux, WASI, Windows GNU, and macOS x86_64/AArch64; runtime/archive and hosted execution not run |
| Artifact signing | NOT EXECUTED | no authorized key supplied |
| Hosted CI | NOT EXECUTED | intentionally skipped per user request |

## Decision

`RELEASE GATE: HOLD`.

Local compiler, `.mn`, native OpenVINO, and MLIR regression evidence is strong for x86_64 Linux. Root/fuzz advisory scans and pinned cross-target compile checks also pass. This is not evidence for unexecuted hosted CI, target runtime/archive behavior, physical GPU/NPU execution, or signed provenance.
