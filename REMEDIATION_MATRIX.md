# Remediation matrix

Date: 2026-12-11

| Finding / area | Root fix | Evidence | State |
|---|---|---|---|
| VXN-012 SBOM identity omission | Regenerate inventory and SPDX from root and fuzz lockfiles | `inventory.py`, `check_sbom.py` | FIXED AND VERIFIED |
| VXN-032 dependency advisory | Update `mn-lsp` `serde_json` from `1.0.145` to `1.0.157`; refresh lockfile and notices | `cargo-audit`, workspace tests | FIXED AND VERIFIED |
| LSP untrusted framing | Bounded headers, frame size, queues, and regression tests | `crates/mn-lsp/src/main.rs` | FIXED AND VERIFIED |
| CI action mutability | Pin existing actions to full commit SHA; read-only permissions; no checkout credentials | `check_workflows.py` | FIXED AND VERIFIED |
| VXN-017 artifact provenance | Add archive metadata/checksum/signature verification without fabricating signatures | `verify_provenance.py` | PARTIAL, SIGNING OPEN |
| VXN-025/026/027 native OpenVINO | Add checked C FFI/session lifecycle, cooperative cancellation, persistent in-process sessions, same-process cache-compilation serialization, bounded cache entries, and request limiting; rerun SDK boundary tests with external SDK | `crates/mn-backend-openvino/bridge.c`, `crates/mn-backend-openvino/src/runtime.rs`, `scripts/security/check_native_environment.py` | IMPLEMENTED PARTIAL; current SDK preflight and 4 backend tests PASS; hardware/service qualification open |
| VXN-030 hosted/cross-platform evidence | Keep workflow matrix and report skipped execution honestly; local native gates are separate | `SECURITY_TEST_MATRIX.md` | NOT EXECUTED for hosted/cross-platform |

Historical audit IDs not listed here were not reconstructed without source evidence. They remain historical or unverified, not confirmed current vulnerabilities.

## Release gate

`HOLD` until all P0 release evidence is available: hosted CI or equivalent authorized runner evidence, signed artifact provenance, and required native/platform qualification.
