# C01 Feature Gap Report

> Historical C01 gap report. Current source status and later evidence are indexed by [`CURRENT_STATUS.md`](CURRENT_STATUS.md).

**Historical verification baseline:** `6d900212632096c6d5134ef5f5fce5fd30c4d76e`
**Purpose:** Compare the universal compiler mandate with actual source evidence without starting C02.

## Current remediation note

This gap report compares the completion mandate with source evidence. Current local remediation verified the default workspace, OpenVINO SDK boundary tests, LLVM/MLIR bounded suites, and both lockfiles with cargo-audit. Hardware, hosted CI, signing, and broad compiler scope remain gaps.

## 1. Summary

Mongolia currently has a useful and tested foundation, not the complete compiler described by the universal prompt. The largest gap is scope: the source language is deliberately bounded, while the prompt describes a long-term roadmap covering general control flow, ownership, a full type system, a standard library, native compilation, heterogeneous devices, packages, and ecosystem tooling.

The first implementation gap that should be specified before coding is C02 language semantics: general control flow and function execution semantics. It must be designed without silently changing the current v0.1-compatible subset.

## 2. Gap classification

| Priority | Gap | Current evidence | Correct classification | Next gate |
|---|---|---|---|---|
| Foundation | Global Cargo config injects nightly-only flags into stable commands | User-global `/home/arajim/.cargo/config.toml`; pinned commands under isolated config pass | Local environment hazard, repository pin verified | Keep CI/release environments free of incompatible global flags |
| Foundation | Optional OpenVINO SDK is external | `mn-backend-openvino/build.rs` requires `OPENVINO_ROOT`; current 2025.4 runtime layout passed preflight and 4 backend tests | Environment-dependent prerequisite, not default source defect | Keep SDK external and run SDK-backed CI when authorized |
| Foundation | Optional `mlir-opt` is external | `mn-cli/src/mlir.rs` requires version `19.1.7`; current complete toolchain passed preflight and Phase 16–18 | Environment-dependent prerequisite, not default source defect | Select verified LLVM/MLIR tools through `MN_MLIR_TOOLS` |
| Foundation | Dependency advisory scan | `cargo-audit 0.22.1` scanned root/fuzz lockfiles with zero findings | PASS for current local lockfiles; hosted scheduled evidence remains open | Repeat in hosted scheduled/release jobs |
| C02 | General `if`, loop bodies, `break`, `continue`, and ordinary control flow | `SPEC.md` reserves much of this syntax; parser supports bounded callback-style `Each` | Not implemented | Approve semantics before parser/checker/runtime changes |
| C02 | Recursive functions and general call/control-flow behavior | Current call path is bounded and validated; general control-flow semantics are not complete | Partial / gap | Add semantic rules and differential tests |
| C02 | Closures and explicit capture semantics | No complete closure capture model | Not implemented | Specify captures, lifetime/ownership dependency, and VM representation |
| C03 | General multi-field structs, tuples, arbitrary enums and patterns | Current data/nominal implementation is bounded | Partial / gap | Design layout, matching, diagnostics, and execution invariants |
| C04 | Full generics and traits | Bounded scalar/nominal subset only | Partial / gap | Define inference, specialization, coherence, associated types, and resource limits |
| C05 | General ownership, borrowing, lifetimes and aliasing | Bounded explicit immutable `move` is supported for local/parameter strings and rank-2 tensors; borrowing, lifetimes, mutation, references, and general aliasing remain unsupported. C05-R1 also hardens internal immutable runtime scope checkpoints and charged value-read boundaries | `IMPLEMENTED_PARTIAL`; bounded move is implemented and verified, while the general ownership model remains a gap | Specify source memory model and safety proof obligations before expanding syntax |
| C06 | Complete generic standard library | C06-R1 qualifies the compiler-owned core/math/collections/string/error/tensor/nn surface across reference/MNVM/MNBC; collections remain integer-only and IO/filesystem/time/random/convert remain planned | Partial / gap | Establish generic allocation, ownership, error, complexity and portability contracts before adding portable modules |
| C07 | General native compiler | Native AOT accepts a bounded Linux x86-64 subset | Partial / gap | Broaden MIR/SSA and backend coverage only after semantics stabilize |
| C08 | Stable C/Rust ABI and general FFI | Selected audited adapters exist | Partial / gap | Ratify ABI/layout/unwinding/ownership contracts |
| C09 | Threads, atomics, async/await and structured concurrency | No complete executable language semantics | Not implemented | Define memory model and cancellation/resource rules first |
| C10 | General SIMD/vectorization/performance pipeline | Bounded native CPU optimization evidence exists | Partial / gap | Add semantics-preserving optimization acceptance tests and measurements |
| C11 | N-dimensional/dynamic tensors, views, broadcasting | Static positive rank-2 CPU `f64` only | Partial / gap | Define shape, stride, dtype and allocation rules |
| C12 | General automatic differentiation | First-order pure scalar/matrix subset | Partial / gap | Define effects, control flow, custom rules and verification |
| C13 | Physical GPU/device execution | No physical hardware qualification | Not implemented for supported release | Keep backends optional and qualify hardware separately |
| C14 | JIT and tiered execution | Proposal only | Deferred by design | Revisit after stable interpreter/VM/native semantics |
| C16 | Mongolia package resolver/registry/publishing | Local project markers only | Partial / gap | Define lockfile, source identity, signatures and permission model |
| C17 | Full LSP/formatter/debugger/profiler/REPL | Bounded LSP/debug path | Partial / gap | Expand only against stable semantic revisions and position encoding |
| C18 | Full compiler security isolation | Input/resource checks exist; no process sandbox | Partial / gap | Define trust boundaries and process/capability isolation |
| C19 | Universal performance comparison | One-host baseline only | Verification gap | Add controlled hosts and reproducible cross-backend workloads |
| C20 | Stable v1.0 release | Release gate HOLD | Blocked | Resolve signing, CI, platform, dependency, and residual scope gates |

## 3. Immediate C02 boundary

C02 should not attempt to implement the whole table. The bounded next phase should address only:

1. Normative evaluation order and control-flow semantics.
2. General statement/block representation, if approved.
3. A clearly scoped loop form and its bilingual aliases.
4. Recursion and return-path validation.
5. Closure design only if its capture semantics can be specified without pretending ownership is already implemented.
6. Reference-interpreter behavior first, followed by MNVM differential coverage.

Mutable bindings, borrowing, lifetimes, general ownership, general collections, package resolution, GPU code, and broad native lowering remain outside C02 unless separately authorized. The bounded C05 explicit immutable `move` feature is documented separately and is not a general ownership model.

## 4. Documentation gaps

Several existing documents combine historical snapshots with current or proposed claims. This creates a status-discovery gap even where source behavior is correct. C01 records the discrepancies in `C01_REPOSITORY_AUDIT.md`; it does not rewrite historical reports. A later documentation pass should nominate a single current status index and link every historical report as dated evidence.

## 5. Release-impacting gaps

The following are release blockers or qualification gaps, not C02 implementation tasks:

- Artifact signing/provenance key and authorized signature are absent.
- Hosted GitHub Actions evidence is unavailable for this baseline.
- Hosted CI and target runtime execution remain unexecuted. Local pinned `cargo check` passed for AArch64 Linux, WASI, Windows GNU, and macOS x86_64/AArch64.
- Artifact signing/provenance key and authorized signature are absent.
- Physical GPU/NPU execution and distributed OpenVINO service behavior remain outside qualification. Current source-level cancellation, persistent in-process sessions, same-process cache-compilation serialization, bounded cache entries, request limiting, and four SDK-backed/unit tests do not replace live hardware or distributed-service tests.

C05-R1 does not change the release blockers. Hosted CI, target runtime execution, physical GPU/NPU/OpenVINO service qualification, signing, and provenance remain open. The correct release recommendation remains **HOLD**.
