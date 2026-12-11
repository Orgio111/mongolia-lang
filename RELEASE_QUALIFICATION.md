# Release qualification

Candidate version: `0.4.0-dev.3`

Current source is a development release. This document records local evidence and does not promote it to `v1.0.0`.

## Required gates

| Gate | Result | Evidence |
|---|---|---|
| Source manifests and lockfiles | PASS | `cargo metadata --locked`; no conflict markers |
| Locked build and tests | PASS | Pinned Rust 1.100.0: debug/release workspace build and test, format, strict Clippy |
| `.mn` language conformance | PASS | `scripts/verify.py`, `verify_install.py`; English/Mongolian aliases retained |
| Dependency advisories | NOT_EXECUTED | `cargo-audit` is not installed in current PATH; prior 0.22.1 result is historical local evidence |
| SBOM and license inventory | PASS | `scripts/release/inventory.py`, `check_sbom.py` |
| Fuzzing | PASS | Five targets, 5,000 runs each, no crash artifact |
| Miri | PASS | 50 passed, 3 ignored |
| ASan stress | PASS | 3 tests |
| LSP transport regression | PASS | unit plus `scripts/phase22_protocol.py` |
| Workflow policy | PASS | `scripts/security/check_workflows.py` |
| Native OpenVINO | BLOCKED / PARTIAL | Current source has cancellation, persistent in-process sessions, request/cache bounds, and SDK preflight; current SDK-backed build and conformance are blocked by missing `OPENVINO_ROOT` |
| MLIR | NOT_EXECUTED | Current environment has no verified `mlir-opt` 19.1.7; prior phase results are historical local evidence |
| Cross-platform archives | BLOCKED / PARTIAL | Pinned local `cargo check` passed for AArch64 Linux, WASI, Windows GNU, and macOS x86_64/AArch64; runtime/archive and hosted execution not run |
| Artifact signing | NOT EXECUTED | no authorized key supplied |
| Hosted CI | NOT EXECUTED | intentionally skipped per user request |

## Decision

`RELEASE GATE: HOLD`.

Local compiler and `.mn` regression evidence is current for x86_64 Linux. Earlier native OpenVINO, MLIR, and advisory results are historical local evidence; current SDK/tool and cargo-audit prerequisites are unavailable. This is not evidence for hosted CI, target runtime/archive behavior, physical GPU/NPU execution, or signed provenance.
