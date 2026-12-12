# C01 Acceptance Decision

**Phase:** C01 — Repository Recovery and Baseline
**Historical verification baseline HEAD:** `6d900212632096c6d5134ef5f5fce5fd30c4d76e`
**Branch:** `security-remediation-20261209`
**Date:** 2026-12-11 (historical C01 decision)

> Current status and later local evidence are indexed by [`CURRENT_STATUS.md`](CURRENT_STATUS.md).

## Decision

```text
C01: ACCEPTED FOR BASELINE
C02–C04: ACCEPTED FOR BOUNDED DEVELOPMENT SUBSETS
RELEASE QUALIFICATION: BLOCKED / HOLD
```

C01 met its repository-recovery, source-audit, implementation-inventory, and local-baseline objectives. It did not and was not intended to complete the compiler roadmap or release qualification.

## Acceptance criteria

| Criterion | Result | Evidence |
|---|---|---|
| Actual branch, HEAD, workspace, and toolchain captured | PASS | `C01_REPOSITORY_AUDIT.md` |
| Current source inspected instead of trusting aspirational docs | PASS | `C01_SOURCE_IMPLEMENTATION_MATRIX.md` |
| Cargo metadata and lockfile validated | PASS | `C01_BUILD_VERIFICATION.md` |
| Default workspace build and test baseline executed | PASS | Debug/release build and test commands |
| Formatting and strict Clippy executed | PASS | C01 build report |
| Optional OpenVINO/MLIR boundaries distinguished from default build | PASS | C01 audit/build/security reports |
| Historical documentation conflicts recorded | PASS | C01 audit and recovery reports |
| Feature inventory uses required status enum | PASS | `COMPILER_FEATURE_REGISTRY.json` |
| Benchmark baseline executed with reproducible environment | PASS | `C01_BASELINE_BENCHMARKS.md` |
| No fabricated unavailable verification | PASS | Audit, security, and build reports mark blocked/not executed items |
| C02–C04 bounded source implementation and regression evidence | PASS | C02/C03/C04 acceptance reports and current HEAD |
| Current advisory scan | PASS | `cargo-audit 0.22.1`, root/fuzz lockfiles, zero findings |

## Evidence limits

The following prevent a release acceptance decision:

- Hosted CI and cross-platform runtime execution were not run. Local pinned cross-target compile checks passed for AArch64 Linux, WASI, Windows GNU, and macOS x86_64/AArch64.
- The user's global Cargo config injects nightly-only flags; stable validation required isolated HOME/Cargo configuration.
- Artifact signing/provenance key and authorized signature are absent.
- Physical GPU/NPU and broader OpenVINO service semantics are not qualified.
- Current native/MLIR paths cover bounded Linux x86-64 subsets only; current MLIR toolchain-backed Phase 16–18 execution passed within that boundary.
- OpenVINO SDK-backed unit/FFI tests and bounded live CPU qualification passed for inference, same-process session/cache reuse, eight concurrent callers, bad-cache recovery, and cooperative cancellation. Intel physical GPU/NPU inference, cross-process cache behavior, distributed service behavior, and production-scale load remain unqualified.

These are recorded as limitations, not silently converted to PASS. The current cargo-audit root and fuzz scans pass with zero findings; this does not close hosted, hardware, signing, or release qualification.

## Current implementation conclusion

Mongolia is a functioning, tested bounded compiler/runtime foundation. The current supported scope is materially narrower than the universal completion prompt. `SPEC.md`, actual source, and the C01 registry are the baseline for future work; proposal documents do not promote unsupported features to implemented status.

## Next authorization gate

C02–C04 bounded implementation is complete and committed at the recorded baseline. Future phases still require separate bounded authorization. Ownership, package registry, GPU, JIT, and broad native expansion remain outside the accepted scope.
