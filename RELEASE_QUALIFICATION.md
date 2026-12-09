# Release qualification

Candidate version: `0.4.0-dev.3`

Current source is a development release. This document records local evidence and does not promote it to `v1.0.0`.

## Required gates

| Gate | Result | Evidence |
|---|---|---|
| Source manifests and lockfiles | PASS | `cargo metadata --locked`; no conflict markers |
| Locked build and tests | PASS | `cargo build/test --workspace --locked` |
| `.mn` language conformance | PASS | `scripts/verify.py`, `verify_install.py`; English/Mongolian aliases retained |
| Dependency advisories | PASS | `cargo-audit 0.22.1` on both lockfiles, zero advisories |
| SBOM and license inventory | PASS | `scripts/release/inventory.py`, `check_sbom.py` |
| Fuzzing | PASS | Five targets, 5,000 runs each, no crash artifact |
| Miri | PASS | 50 passed, 3 ignored |
| ASan stress | PASS | 3 tests |
| LSP transport regression | PASS | unit plus `scripts/phase22_protocol.py` |
| Workflow policy | PASS | `scripts/security/check_workflows.py` |
| Native OpenVINO | PASS | OpenVINO 2025.4.0 C SDK build, `mn-infer devices` (`CPU`, `GPU`), and `tools/openvino/conformance.py` passed |
| MLIR | PASS | LLVM/MLIR 19.1.7; phase16, phase17 `--all-levels`, phase18 kernel checks, and ignored differential test passed |
| Cross-platform archives | NOT EXECUTED | non-Linux targets not installed |
| Artifact signing | NOT EXECUTED | no authorized key supplied |
| Hosted CI | NOT EXECUTED | intentionally skipped per user request |

## Decision

`RELEASE GATE: HOLD`.

Local compiler, `.mn`, native OpenVINO, and MLIR regression evidence is strong for x86_64 Linux. It is not evidence for unexecuted hosted CI, signed provenance, or cross-platform gates.
