# Remediation matrix

Date: 2026-12-11

| Finding / area | Root fix | Evidence | State |
|---|---|---|---|
| VXN-012 SBOM identity omission | Regenerate inventory and SPDX from root and fuzz lockfiles | `inventory.py`, `check_sbom.py` | FIXED AND VERIFIED |
| VXN-032 dependency advisory | Update `mn-lsp` `serde_json` from `1.0.145` to `1.0.157`; refresh lockfile and notices | `cargo-audit`, workspace tests | FIXED AND VERIFIED |
| LSP untrusted framing | Bounded headers, frame size, queues, and regression tests | `crates/mn-lsp/src/main.rs` | FIXED AND VERIFIED |
| CI action mutability | Pin existing actions to full commit SHA; read-only permissions; no checkout credentials | `check_workflows.py` | FIXED AND VERIFIED |
| VXN-017 artifact provenance | Add source commit and optional hosted workflow identity to BUILD.json; verify metadata/checksums/signatures without fabricating signatures | `scripts/release/build_binary.py`, `scripts/release/verify_provenance.py` | PARTIAL, signing/attestation open |
| VXN-025/026/027/029 native OpenVINO | Add checked C FFI/session lifecycle, cooperative cancellation, persistent in-process sessions, same-process cache-compilation serialization, bounded cache entries, request limiting, and live qualification harness | `crates/mn-backend-openvino/bridge.c`, `crates/mn-backend-openvino/src/runtime.rs`, `SECURITY_TEST_MATRIX.md` | IMPLEMENTED PARTIAL; SDK unit and live CPU bounded tests PASS; Intel hardware/distributed service open |
| VXN-030 hosted/cross-platform evidence | Keep workflow matrix and report skipped execution honestly; local native gates are separate | `SECURITY_TEST_MATRIX.md` | NOT EXECUTED for hosted/cross-platform |

| Physical CUDA qualification | Run exact RTX 4050/NVRTC 13.5 f64 workloads against MNVM and compute-sanitizer | `GPU_CAPABILITY_MATRIX.md`, `tools/cuda/README.md` | PASS, bounded; general GPU scope open |
| Distributed OpenVINO service | No service/API/worker protocol exists to qualify | `SECURITY_TEST_MATRIX.md`, `RELEASE_QUALIFICATION.md` | NOT IMPLEMENTED / NOT APPLICABLE |

Historical audit IDs not listed here were not reconstructed without source evidence. They remain historical or unverified, not confirmed current vulnerabilities.

## Release gate

`HOLD` until all P0 release evidence is available: hosted CI or equivalent authorized runner evidence, signed artifact provenance, and required native/platform qualification.
