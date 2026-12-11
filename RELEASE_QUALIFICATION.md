# Release qualification

Candidate version: `0.4.0-dev.3`

Current source is a development release. This document records local evidence and does not promote it to `v1.0.0`.

## Required gates

| Gate | Result | Evidence |
|---|---|---|
| Source manifests and lockfiles | PASS | `cargo metadata --locked`; no conflict markers |
| Locked build and tests | PASS | Pinned Rust 1.100.0: debug/release workspace build and test, format, strict Clippy |
| `.mn` language conformance | PASS | `scripts/verify.py`, `verify_install.py`; English/Mongolian aliases retained |
| Dependency advisories | PASS | Standalone `cargo-audit 0.22.1` scanned root/fuzz lockfiles; 0 findings |
| SBOM and license inventory | PASS | `scripts/release/inventory.py`, `check_sbom.py` |
| Fuzzing | PASS | Five targets, 5,000 runs each, no crash artifact |
| Miri | PASS | 50 passed, 3 ignored |
| ASan stress | PASS | 3 tests |
| LSP transport regression | PASS | unit plus `scripts/phase22_protocol.py` |
| Workflow policy | PASS | `scripts/security/check_workflows.py` |
| Native OpenVINO | PASS / PARTIAL | Current SDK-backed backend tests 4/4 pass and preflight finds required libraries; physical GPU/NPU, live service, and distributed semantics remain unqualified |
| MLIR | PASS / PARTIAL | LLVM/MLIR 19.1.7 current toolchain; Phase 16/17/18 and runner differential pass for bounded Linux x86-64 CPU scope |
| Cross-platform archives | BLOCKED / PARTIAL | Pinned local `cargo check` passed for AArch64 Linux, WASI, Windows GNU, and macOS x86_64/AArch64; runtime/archive and hosted execution not run |
| Artifact signing | NOT EXECUTED | no authorized key supplied |
| Hosted CI | NOT EXECUTED | intentionally skipped per user request |

## Decision

`RELEASE GATE: HOLD`.

Local compiler and `.mn` regression evidence is current for x86_64 Linux. Current OpenVINO SDK boundary, MLIR/native bounded, and advisory evidence is also current within its documented scope. This is not evidence for hosted CI, target runtime/archive behavior, physical GPU/NPU execution, live distributed OpenVINO service behavior, or signed provenance.
