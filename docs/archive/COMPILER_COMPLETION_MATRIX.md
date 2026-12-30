# Compiler Completion Matrix

**Phase baseline:** C20 gate = HOLD for 0.4.0-dev.3 (C17-C20 bounded evidence accepted locally)
**Phase baseline (historical):** C16 accepted the bounded offline package graph and locked-build workflow after C15 cross-target compile and Linux host package qualification
**C16 verification baseline:** `a057fb12205699fb16c5745101802997bd813e6f`
**C16 decision:** `C16_ACCEPTANCE_DECISION.md`
**Machine-readable source:** `COMPILER_FEATURE_REGISTRY.json`

This matrix is an index, not a replacement for the canonical specifications. Status describes actual evidence through the accepted C12 scope, not the ambition of the universal compiler prompt.

## Status vocabulary

- `IMPLEMENTED_AND_VERIFIED` — implemented and executed within a stated boundary.
- `IMPLEMENTED_PARTIAL` — real implementation exists, but scope is bounded or incomplete.
- `IMPLEMENTED_UNVERIFIED` — implementation/source exists but current evidence is insufficient.
- `NOT_IMPLEMENTED` — no supported executable implementation for the feature.
- `EXPERIMENTAL` — executable experimental path without stable support claim.
- `BLOCKED` — required evidence or environment prevents qualification.
- `DEFERRED_BY_DESIGN` — intentionally postponed until prerequisites are stable.

## Current matrix

| Category | Current status | Current implementation boundary | Canonical references | Next gate |
|---|---|---|---|---|
| Repository/toolchain | `IMPLEMENTED_AND_VERIFIED` | Locked five-package workspace builds/tests locally under declared Rust 1.100.0; isolated config needed because global Cargo config injects nightly-only flags | `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `C01_BUILD_VERIFICATION.md` | Keep pinned environment reproducible in hosted CI |
| Lexer/Unicode | `IMPLEMENTED_AND_VERIFIED` | UTF-8, NFC, XID, bilingual aliases, spans, selected confusable checks | `SPEC.md`, `grammar.ebnf`, `crates/mn-core/src/frontend/lexer.rs` | Broader Unicode security policy |
| Parser/AST | `IMPLEMENTED_PARTIAL` | Bounded expressions/functions/tensors/data/project forms plus C02 `if/else`, ordinary `for`, `break`, and `continue` | `SPEC.md`, `grammar.ebnf`, `C02_SEMANTIC_AMENDMENT.md`, parser source | Broader expressions, loops, closures, and pattern syntax |
| Type/shape checking | `IMPLEMENTED_PARTIAL` | Scalar and positive static rank-2 tensor checks plus C02 condition, loop-target, scope, return-path, and reachability checks | `SPEC.md`, `C02_SEMANTIC_AMENDMENT.md`, `TYPE_SYSTEM_SPECIFICATION.md`, checker source | Define broader type/control-flow invariants |
| Reference runtime | `IMPLEMENTED_AND_VERIFIED` | Validated AST execution with depth/fuel/output/allocation bounds, accepted C02-C04 semantics, and C05-R1 fallible lexical checkpoints that avoid block-wide value cloning | `SPEC.md`, `C02_ACCEPTANCE_DECISION.md`, `C05_SEMANTIC_AMENDMENT.md`, runtime source | Broader semantics and differential expansion |
| MNVM/MNBC | `IMPLEMENTED_PARTIAL` | Version 6 codec/verifier/executor for accepted C03 multi-field nominal records, C02 scoped control flow, and C05 bounded explicit immutable move; MNBC 1–5 remain decodable where their feature requirements are satisfied | `C03_ACCEPTANCE_DECISION.md`, `C05_ACCEPTANCE_DECISION.md`, `BYTECODE_SPECIFICATION.md`, `VM_ARCHITECTURE.md`, machine source | Broader control-flow/value support and native parity |
| Modules/project | `IMPLEMENTED_PARTIAL` | Trusted local project/module path behavior | `MODULE_SYSTEM_SPECIFICATION.md`, project source | Separate compilation and package identity |
| Generics/traits/nominal data | `IMPLEMENTED_PARTIAL` | Function-level generics support one or two independent scalar parameters over i64, f64, bool, and string with eager specialization; local unary traits and C03 immutable same-scalar records remain bounded | `GENERICS_SPECIFICATION.md`, `TRAIT_SYSTEM_SPECIFICATION.md`, `C04_SEMANTIC_AMENDMENT.md`, `C03_SEMANTIC_AMENDMENT.md` | Generic records with independent parameters, nested generic storage, associated types, trait objects, blanket implementations, and broader coherence |
| Tensor/AD | `IMPLEMENTED_PARTIAL` | C11 qualifies positive static rank-2 CPU `f64`, exact-shape elementwise arithmetic, rectangular matmul, transpose/sum, checked limits, and reference/MNVM/MNBC parity; C12 qualifies first-order pure scalar/static rank-2 AD with `grad`, `jvp`, `vjp`, numerical checks, bilingual parity, and bounded rejection | `SPEC.md`, `TENSOR_TYPE_SYSTEM.md`, `C11_BUILD_VERIFICATION.md`, `C12_EXECUTION_PLAN.md`, `C12_BUILD_VERIFICATION.md`, `AUTODIFF_SPECIFICATION.md` | Dynamic/N-D shapes, views/strides/broadcasting/device ownership, higher-order/control-flow/effect/multi-parameter AD, and broader backend support |
| MLIR/native CPU and private C ABI | `IMPLEMENTED_PARTIAL` | Optional LLVM/MLIR 19.1.7 bounded MLIR and Linux x86-64 AOT paths pass C07/C08 regression; private ABI v1 has named C/C++ declarations, explicit OK/trap/ABI-error statuses, null/nested-call rejection, trap reset, and independent C11/C++20 consumers; cross-block locals and C03 multi-field native lowering remain unsupported | `C07_NATIVE_COMPILER_REPORT.md`, `C07_BUILD_VERIFICATION.md`, `C08_INTEROPERABILITY_REPORT.md`, `C08_BUILD_VERIFICATION.md`, `NATIVE_ABI_SPECIFICATION.md` | Public FFI/shared-library ABI, SSA block arguments, native multi-field lowering, and broader target support require separate contracts |
| CPU optimization and dispatch | `IMPLEMENTED_AND_VERIFIED` | Bounded native Linux x86-64 path uses strict O0-O3 pipelines, fixed four-column matmul, runtime AVX2 selection and forced baseline fallback; MLIR/native differential, sanitizer kernel checks and two current strict 4x4 gates pass | `C10_EXECUTION_PLAN.md`, `C10_BUILD_VERIFICATION.md`, `C10_ACCEPTANCE_DECISION.md`, `CPU_OPTIMIZATION_SPECIFICATION.md` | Qualify other CPU targets, general vectorization, production PGO/LTO/cache policy and cross-platform runtime |
| OpenVINO | `IMPLEMENTED_PARTIAL` | Optional C SDK bridge has admission before worker creation, one absolute timeout budget, cancellation-aware limiter/cache/session waits, monotonic native timeout tracking, cooperative cancel-and-drain, persistent in-process sessions, bounded request/cache handling, and generic GPU device resolution; C09 SDK tests, external-fixture live CPU/cache/cancellation run, Python static/dynamic/INT8 conformance, and bounded GPU Add inference pass | `C09_EXECUTION_PLAN.md`, `C09_BUILD_VERIFICATION.md`, `C09_ACCEPTANCE_DECISION.md` | Qualify Intel NPU, cross-process/production cache behavior, and distributed service semantics |
| LSP/developer tools | `IMPLEMENTED_PARTIAL` | Bounded LSP/debug paths and CLI tooling | `LSP_PROTOCOL_SUPPORT.md`, `DEBUGGER_ARCHITECTURE.md` | Multi-document/full semantic tooling |
| Standard library | `IMPLEMENTED_PARTIAL` | Compiler-owned `std::core`, `math`, `collections`, `string`, `error`, `tensor`, and `nn` surface; C06-R1 verifies documented APIs across reference/MNVM/MNBC and bilingual imports | `STANDARD_LIBRARY_SPECIFICATION.md`, `C06_SEMANTIC_AMENDMENT.md`, `crates/mn-core/tests/c06.rs`, `std/` | Generic portable collections, IO/filesystem/time/random/convert modules, package delivery, and broader tensor/library contracts |
| Package/build ecosystem | `IMPLEMENTED_PARTIAL` | C16 offline exact-version resolver supports local path/unpacked registry dependencies, deterministic source staging, `mn.lock` hashes, private build/test staging, and bounded compiler subprocesses; public registry/network/publish/signature/yank features remain absent | `C16_ACCEPTANCE_DECISION.md`, `C16_BUILD_VERIFICATION.md`, `PACKAGE_MANIFEST_SPEC.md`, `LOCKFILE_SPEC.md`, `PACKAGE_SECURITY_MODEL.md` | Archive/authenticated registry, signatures/provenance, yanking, feature/range solving, package namespaces and sandboxing |
| Security/supply chain | `IMPLEMENTED_PARTIAL` | Local workflow/SBOM/fuzz/Miri/ASan/runtime gates exist; current local run passes workflow/SBOM checks, workspace gates, and root/fuzz `cargo-audit` scans with zero findings | `SECURITY.md`, `SECURITY_TEST_MATRIX.md`, `FINDINGS_REGISTER.json`, `C09_BUILD_VERIFICATION.md` | Hosted CI repetition, signing, provenance, process isolation |
| Cross-platform/release | `IMPLEMENTED_PARTIAL` | C15 host Linux GNU archive has two-build/checksum/installer/CLI evidence; installed AArch64 Linux GNU, WASI, and Apple targets pass compile-only checks; foreign runtime, hosted CI, musl/MSVC package, Apple package, signing, and provenance remain open | `TARGET_SUPPORT_MATRIX.md`, `C15_BUILD_VERIFICATION.md`, `C15_ACCEPTANCE_DECISION.md`, `RELEASE_QUALIFICATION.md` | Hosted target execution and authenticated artifacts |
| Immutable runtime scope lifetime | `IMPLEMENTED_AND_VERIFIED` | C05-R1 binding stack/checkpoints restore lexical scopes on all block exits; tensor/string reads remain explicit charged copies | `C05_SEMANTIC_AMENDMENT.md`, `C05_ACCEPTANCE_DECISION.md`, `RUNTIME_MEMORY_MODEL.md` | Broader runtime/resource boundaries only with separate scope |
| Explicit immutable move | `IMPLEMENTED_AND_VERIFIED` | C05-R2 consumes local/parameter string and rank-2 tensor bindings; read-after-move and repeated move return `E_MOVE`; reference/MNVM/MNBC parity and MNBC v6 opcode 37 verified | `SPEC.md`, `C05_SEMANTIC_AMENDMENT.md`, `C05_ACCEPTANCE_DECISION.md`, `BYTECODE_SPECIFICATION.md` | Add only with separate contracts: borrowing, lifetimes, mutation, collections, native/device ownership |
| Ownership/borrowing | `IMPLEMENTED_PARTIAL` | Bounded explicit move exists; general ownership, borrowing, lifetimes, references/views, mutation, implicit moves, and unsafe language remain unsupported | `SPEC.md`, `RUNTIME_MEMORY_MODEL.md`, `C01_FEATURE_GAP_REPORT.md` | Normative borrow/alias/drop model and implementation |
| GPU hardware | `IMPLEMENTED_PARTIAL` | C13 re-executed bounded physical NVIDIA CUDA worker evidence on RTX 4050 for f64 elementwise, sum, rectangular matmul, malformed protocol, failure diagnostics, cleanup, and sanitizer checks; WebGPU is blocked because Python `wgpu` is absent; OpenVINO Add inference remains bounded on local Intel UHD `GPU.0` and NVIDIA RTX 4050 `GPU.1`; NPU and broad GPU semantics remain unqualified | `C13_BUILD_VERIFICATION.md`, `C13_ACCEPTANCE_DECISION.md`, `GPU_CAPABILITY_MATRIX.md`, `tools/cuda/README.md` | Qualify WebGPU when its external dependency is available and define any broader backend contract before implementation |
| JIT/hybrid | `DEFERRED_BY_DESIGN` | C14 qualifies interpreter, optimized/unoptimized MNVM, MNBC, and bounded native AOT parity; no executable JIT, Cranelift, tiering, OSR, deoptimization, or code cache exists | `JIT_ARCHITECTURE.md`, `C14_BUILD_VERIFICATION.md`, `verification/c14/C14_HYBRID_CONFORMANCE.json` | Implement and security-review a measured JIT only after stable MIR/SSA, ABI, W^X, guards, deoptimization, and resource-limit contracts exist |

## Release gate

```text
RELEASE GATE: HOLD
```

C16 acceptance is a bounded development-phase decision, not a v1.0 release decision. Use `C16_ACCEPTANCE_DECISION.md` and `C16_BUILD_VERIFICATION.md` for package evidence; use `C15_ACCEPTANCE_DECISION.md` and `C15_BUILD_VERIFICATION.md` for target/package evidence; use `C14_ACCEPTANCE_DECISION.md` and `C14_BUILD_VERIFICATION.md` for hybrid evidence; use `C13_ACCEPTANCE_DECISION.md` and `C13_BUILD_VERIFICATION.md` for device evidence; use `C12_ACCEPTANCE_DECISION.md` and `C12_BUILD_VERIFICATION.md` for AD evidence; use `C11_ACCEPTANCE_DECISION.md` for tensor evidence; and use `C10_ACCEPTANCE_DECISION.md` for CPU evidence. Source-level ownership/borrowing, public FFI, authenticated package distribution, hosted CI, foreign platform runtime, NPU, signing, provenance, and executable JIT gates keep release `HOLD`.


## C17-C20 (accepted bounded, 2026-12-13)

| Phase | Status | Evidence |
|---|---|---|
| C17 Toolchain | IMPLEMENTED_AND_VERIFIED (bounded) | `C17_ACCEPTANCE_DECISION.md`, `verification/c17/` |
| C18 Security | IMPLEMENTED_AND_VERIFIED (bounded; fuzz runs NOT_EXECUTED where tool absent) | `C18_ACCEPTANCE_DECISION.md`, `verification/c18/` |
| C19 Benchmarks | IMPLEMENTED_AND_VERIFIED (local debug) | `C19_ACCEPTANCE_DECISION.md`, `verification/c19/` |
| C20 Release | IMPLEMENTATION HOLD; v1.0.0 NOT CLAIMED | `C20_ACCEPTANCE_DECISION.md`, `verification/c20/` |
