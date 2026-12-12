# Compiler Completion Matrix

**Phase baseline:** C04 accepted bounded subset
**Verification HEAD:** `6d900212632096c6d5134ef5f5fce5fd30c4d76e`
**C04 decision:** `C04_ACCEPTANCE_DECISION.md`
**Machine-readable source:** `COMPILER_FEATURE_REGISTRY.json`

This matrix is an index, not a replacement for the canonical specifications. Status describes actual evidence through accepted C04 scope, not the ambition of the universal compiler prompt.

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
| Reference runtime | `IMPLEMENTED_AND_VERIFIED` | Validated AST execution with depth/fuel/output/allocation bounds and accepted C02 control flow | `SPEC.md`, `C02_ACCEPTANCE_DECISION.md`, runtime source | Broader semantics and differential expansion |
| MNVM/MNBC | `IMPLEMENTED_PARTIAL` | Version 5 codec/verifier/executor for accepted C03 multi-field nominal records and C02 scoped control flow; MNBC 1–4 remain decodable for legacy images | `C03_ACCEPTANCE_DECISION.md`, `BYTECODE_SPECIFICATION.md`, `VM_ARCHITECTURE.md`, machine source | Broader control-flow/value support and native parity |
| Modules/project | `IMPLEMENTED_PARTIAL` | Trusted local project/module path behavior | `MODULE_SYSTEM_SPECIFICATION.md`, project source | Separate compilation and package identity |
| Generics/traits/nominal data | `IMPLEMENTED_PARTIAL` | Function-level generics support one or two independent scalar parameters over i64, f64, bool, and string with eager specialization; local unary traits and C03 immutable same-scalar records remain bounded | `GENERICS_SPECIFICATION.md`, `TRAIT_SYSTEM_SPECIFICATION.md`, `C04_SEMANTIC_AMENDMENT.md`, `C03_SEMANTIC_AMENDMENT.md` | Generic records with independent parameters, nested generic storage, associated types, trait objects, blanket implementations, and broader coherence |
| Tensor/AD | `IMPLEMENTED_PARTIAL` | Rank-2 CPU `f64`; first-order pure AD subset | `TENSOR_TYPE_SYSTEM.md`, `AUTODIFF_SPECIFICATION.md` | Dynamic/N-D shapes and broader AD |
| MLIR/native CPU | `IMPLEMENTED_PARTIAL` | Optional LLVM/MLIR 19.1.7 bounded subsets pass current Phase 16–18 and runner differential on Linux x86-64; C03 multi-field nominal operations return an explicit unsupported diagnostic | `MLIR_TOOLCHAIN_MATRIX.md`, `NATIVE_ABI_SPECIFICATION.md`, `C03_ACCEPTANCE_DECISION.md` | Define native multi-field lowering and broader target support |
| OpenVINO | `IMPLEMENTED_PARTIAL` | Optional C SDK bridge has cancellation, persistent in-process sessions, bounded request/cache handling; SDK tests pass 4/4 and bounded live CPU qualification covers inference, eight-caller session/cache load, bad-cache recovery, and cancellation | `PHASE_21_1_REPORT.md`, backend source, `C01_BUILD_VERIFICATION.md` | Qualify Intel physical GPU/NPU, cross-process/production cache behavior, and distributed service semantics |
| LSP/developer tools | `IMPLEMENTED_PARTIAL` | Bounded LSP/debug paths and CLI tooling | `LSP_PROTOCOL_SUPPORT.md`, `DEBUGGER_ARCHITECTURE.md` | Multi-document/full semantic tooling |
| Standard library | `IMPLEMENTED_PARTIAL` | Small host/builtin/training surface | `STANDARD_LIBRARY_SPECIFICATION.md`, `std/` | Generic portable library contracts |
| Package/build ecosystem | `IMPLEMENTED_PARTIAL` | Local project marker/path support; no general registry | `PACKAGE_MANIFEST_SPEC.md`, `PACKAGE_SECURITY_MODEL.md` | Resolver, lockfile, provenance, signatures |
| Security/supply chain | `IMPLEMENTED_PARTIAL` | Local workflow/SBOM/fuzz/Miri/ASan/runtime gates exist; current cargo-audit scans pass for root/fuzz lockfiles with zero findings | `SECURITY.md`, `SECURITY_TEST_MATRIX.md`, `FINDINGS_REGISTER.json`, `C01_BUILD_VERIFICATION.md` | Hosted CI repetition, signing, provenance, process isolation |
| Cross-platform/release | `BLOCKED` | Local cross-target checks pass for AArch64 Linux, WASI, Windows GNU, and macOS x86_64/AArch64; runtime/hosted/signing gates remain HOLD | `V1_RELEASE_READINESS.md`, `RELEASE_QUALIFICATION.md`, `C01_BUILD_VERIFICATION.md` | Hosted target execution and authenticated artifacts |
| Ownership/borrowing | `NOT_IMPLEMENTED` | Design material only; no supported ownership language | `RUNTIME_MEMORY_MODEL.md`, `DEVICE_RESOURCE_STATE_MACHINE.md` | Normative memory model and implementation |
| Async/concurrency | `NOT_IMPLEMENTED` | No complete executable language contract | `ASYNC_EXECUTION_MODEL.md`, concurrency proposals | Memory model before syntax |
| GPU hardware | `IMPLEMENTED_PARTIAL` | Bounded physical NVIDIA CUDA worker evidence exists for documented f64 workloads; general GPU backend and Intel OpenVINO GPU/NPU remain unqualified | `GPU_CAPABILITY_MATRIX.md`, `tools/cuda/README.md` | Broaden backend contract and qualify additional hardware/workloads |
| JIT/hybrid | `DEFERRED_BY_DESIGN` | Proposal only | `COMPILER_ARCHITECTURE.md`, `UNIFIED_ARCHITECTURE.md` | Stable interpreter/VM/native semantics |

## Release gate

```text
RELEASE GATE: HOLD
```

C04 acceptance is a bounded development-phase decision, not a v1.0 release decision. Use the registry and `C04_ACCEPTANCE_DECISION.md` for exact feature-level evidence, limitations, and acceptance criteria; C03 remains the nominal-data prerequisite.
