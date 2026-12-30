# C01 Recovery Report

> Historical C01 report. Current source status and later evidence are indexed by [`CURRENT_STATUS.md`](CURRENT_STATUS.md).

**Repository:** `Orgio111/mongolia-lang`
**Historical verification baseline HEAD:** `6d900212632096c6d5134ef5f5fce5fd30c4d76e`
**Branch:** `security-remediation-20261209`
**Date:** 2026-12-11

## Current remediation note

The external OpenVINO SDK and LLVM/MLIR tools are supplied outside the repository and were selected explicitly for current local qualification. Current default workspace, OpenVINO SDK boundary tests, MLIR/native bounded suites, and cargo-audit scans pass within documented Linux x86-64 scope. Hardware, hosted, signing, and distributed-service claims remain separate gates.

## 1. Recovery decision

Repository recovery is **COMPLETE FOR LOCAL C01 BASELINE**. The current source, workspace manifests, lockfile, optional backend boundaries, test surface, and historical documentation conflicts were inspected. No destructive Git operation was used. No existing source or user change was overwritten.

The recovery does not mean the universal compiler mandate is complete. It establishes the current implementation boundary and records blockers for later qualification.

## 2. Recovery actions

| Action | Result | Evidence |
|---|---|---|
| Capture branch and exact HEAD | PASS | `security-remediation-20261209`, `6d900212632096c6d5134ef5f5fce5fd30c4d76e` |
| Check initial worktree | PASS | Worktree was clean before C01 report generation |
| Parse locked workspace metadata | PASS | Five workspace packages; three default members |
| Validate Cargo lock usage | PASS | Locked debug/release builds and tests completed |
| Check tracked conflict markers | PASS | No actual tracked merge markers found |
| Inspect actual Rust source | PASS | Frontend, checker, runtime, machine, CLI, LSP, training, OpenVINO trees inspected |
| Compare reports to source | PASS | Stale/historical documents listed in `C01_REPOSITORY_AUDIT.md` |
| Check optional MLIR boundary | PASS | Current external LLVM/MLIR 19.1.7 toolchain; Phase 16–18 and runner differential passed |
| Check optional OpenVINO boundary | PASS / PARTIAL | Current OpenVINO 2025.4 runtime layout; four SDK-backed tests passed; physical/service scope remains open |
| Run baseline build/test/lint | PASS | See `C01_BUILD_VERIFICATION.md` |
| Run benchmark baseline | PASS | See `C01_BASELINE_BENCHMARKS.md` |
| Create machine-readable inventory | PASS | `COMPILER_FEATURE_REGISTRY.json` |

## 3. Git and source integrity

The C02–C04 implementation commits are present at the recorded historical HEAD. The later remediation was committed separately; no user changes were overwritten. No force push, tag, or release operation was performed for this historical report.

`git grep` found no tracked source/configuration merge conflict markers. Broad filesystem matches were intentional content in a fuzz corpus and a third-party license, not unresolved conflicts. Cargo manifests and lockfile remained intact; no blind lockfile regeneration was used.

## 4. Recovered implementation boundary

The source implements a bounded compiler/runtime foundation:

- Bilingual lexer/parser with UTF-8 spans, NFC/XID handling, aliases, limits, and selected confusable checks.
- Static scalar and positive rank-2 tensor checking.
- Immutable bindings and direct function calls.
- Checked reference execution with fuel, depth, output, and allocation policies.
- Bounded MNVM/MNBC codec, verifier, and execution path.
- Local project/module behavior and bounded generic/nominal/data paths.
- First-order AD subset.
- Optional bounded MLIR/native CPU paths.
- Optional OpenVINO C SDK integration.
- Bounded LSP/debug and CPU training paths.

The following were not recovered as complete executable features: general control flow, ownership/borrowing, full ADTs/generics/traits, full standard library, general native code generation, physical GPU execution, async/concurrency language semantics, JIT, cross-platform targets, and a package registry.

## 5. External dependency recovery

### OpenVINO

Current qualified SDK root was extracted from the hash-verified wheel:

```text
/tmp/mn-openvino-2025.4.0/openvino
```

Required header and libraries are under `include` and `libs`; use `LD_LIBRARY_PATH=/tmp/mn-openvino-2025.4.0/openvino/libs`. Four SDK-backed backend tests and the ignored live CPU qualification passed. The SDK is not part of the repository; CPU/GPU device enumeration is not physical GPU/NPU inference qualification. Intel GPU/NPU, cross-process cache, distributed service, and production-scale load remain unqualified.

### MLIR

Current qualified tool path:

```text
/home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin
```

All required tools report LLVM/MLIR `19.1.7`. Phase 16, Phase 17, Phase 18, and the ignored runner differential passed for the bounded Linux CPU subset. The toolchain remains external and is not required by the default workspace.

## 6. Recovered qualification evidence

- Default debug/release workspace builds: PASS.
- Default debug/release workspace tests: PASS.
- Formatting and strict Clippy: PASS.
- SDK-backed OpenVINO backend tests: PASS, 4 tests; bounded live CPU qualification also passed inference, same-process session/cache load, bad-cache recovery, and cancellation. Physical Intel GPU/NPU inference and distributed service behavior remain unqualified.
- MLIR Phase 16, native Phase 17, kernel Phase 18, and runner differential: PASS within bounded Linux x86-64 scope.
- Workflow and SBOM local checks: PASS.
- `cargo-audit 0.22.1` root/fuzz scans: PASS, zero findings.
- Local pinned cross-target checks: PASS for AArch64 Linux, WASI, Windows GNU, and macOS x86_64/AArch64; target runtime and hosted CI remain not executed.
- Signing and physical Intel OpenVINO GPU/NPU execution: not executed/not qualified; bounded NVIDIA CUDA worker evidence is recorded separately in `GPU_CAPABILITY_MATRIX.md`.

## 7. Recovery blockers

1. The repository pin is now active as Rust `1.100.0`; user-global Cargo nightly-only flags require isolated stable validation.
2. OpenVINO and MLIR are external optional toolchains, not repository-contained dependencies.
3. `cargo-audit` is available as a reviewed standalone 0.22.1 binary in the current qualification environment; root/fuzz scans pass with zero findings. Hosted scheduled execution remains open.
4. Local cross-target compile checks pass for AArch64 Linux, WASI, Windows GNU, and macOS x86_64/AArch64; target runtime and hosted CI qualification remain open.
5. Artifact signing/provenance authorization is absent.
6. Historical documentation has conflicting status snapshots.

These blockers are recorded, not hidden. None required a destructive recovery action.

## 8. Recovery outcome

The repository is recovered enough to plan C02 against actual source behavior. The release decision remains:

```text
RELEASE GATE: HOLD
```

C02–C04 bounded language changes are implemented and accepted in subsequent phase reports. Later expansion still requires explicit authorization.
