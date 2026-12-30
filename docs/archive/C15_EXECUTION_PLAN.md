# C15 Execution Plan - Cross-platform compiler

**Phase:** C15
**Date:** 2026-12-13
**Repository:** `Orgio111/mongolia-lang`
**Branch:** `security-remediation-20261209`
**Baseline:** `c639fabe7067bd96e84c54a855d35aa5438d895b`
**Release gate:** `HOLD`

## Objective

Qualify the declared cross-platform compiler boundary without treating cross-target compilation as runtime support. Record target-specific archive, runtime, hosted CI, signing, and provenance evidence separately.

## Scope

- Linux x86-64 GNU host build and packaged CLI.
- Local compile checks for installed AArch64 Linux, WASI, and Apple targets.
- Distribution-target availability checks for Linux musl and Windows MSVC.
- Workflow static policy checks.
- Dependency advisory scan and release-script syntax checks.

Out of scope for local Linux execution:

- Native Windows runtime.
- Native macOS runtime.
- Physical or emulated AArch64 runtime.
- WASI runtime.
- Hosted GitHub Actions execution.
- Artifact signing and hosted provenance.

## Procedure

1. Capture exact HEAD, branch, toolchain, and installed targets.
2. Run locked `cargo check` for each available target.
3. Build the host archive twice with isolated source trees and compare bytes.
4. Verify archive inventory, checksums, installer refusal/success behavior, examples, and CLI exit statuses.
5. Attempt foreign archive builds only where local target/toolchain support exists.
6. Run workflow, Python, advisory, formatting, and whitespace checks.
7. Record blockers as `BLOCKED`, `NOT_EXECUTED`, or `NOT_AVAILABLE`; never promote them to PASS.
8. Update platform, feature, current-status, limitations, and release-qualification documents.

## Acceptance criteria

- Host archive has reproducible two-build evidence and passes package verification.
- Installed foreign targets have explicit compile-only evidence.
- Missing target/linker/runtime/signing prerequisites are recorded with exact blockers.
- Release gate remains `HOLD` until authenticated hosted and target-runtime evidence exists.

Machine-readable evidence: [`verification/c15/C15_PLATFORM_CONFORMANCE.json`](verification/c15/C15_PLATFORM_CONFORMANCE.json).
