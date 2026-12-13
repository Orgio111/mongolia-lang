# C20 Acceptance Decision - Stable compiler release gate

**Decision:** `HOLD — v1.0.0 NOT CLAIMED`
**Verification date:** 2026-12-13 UTC
**Candidate version:** `0.4.0-dev.3` (workspace `Cargo.toml` = binary `mn --version`)

## Gate results (bounded)

| Gate | Result |
|---|---|
| Version consistency (workspace == binary) | PASS |
| Source integrity markers | PASS |
| `cargo metadata --locked` | PASS |
| SBOM tooling present | PASS |
| Provenance verifier present | PASS (unsigned = blocker by design) |
| `cargo-audit` available | PASS |
| Hosted CI runtime evidence | NOT_EXECUTED (GitHub-side) |
| Windows/macOS/ARM/WASM runtime | BLOCKED (compile-only per C15) |
| Physical GPU/NPU | BLOCKED (GPU bounded; NPU not qualified) |
| Artifact signing key | NOT_EXECUTED (absent locally) |

## Rationale

C20 does not promote `0.4.0-dev.3` to `v1.0.0`. Mandatory external gates (hosted CI runs, foreign-platform runtime, NPU execution, signing/provenance keys) cannot be satisfied from this local environment. The bounded C02–C19 scope remains the supported surface.

## Evidence

- `scripts/c20_release_gate.py` → `verification/c20/C20_RELEASE_GATE.json` (decision `HOLD`, zero local FAILs)
- `RELEASE_QUALIFICATION.md`, `CURRENT_STATUS.md`, `KNOWN_LIMITATIONS.md`
