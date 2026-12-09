# Compiler Completion Matrix

**Phase baseline:** C01
**HEAD:** `dbde0ae335b7dea6724a22741e12237bd3729767`
**Machine-readable source:** `COMPILER_FEATURE_REGISTRY.json`

This matrix is an index, not a replacement for the canonical specifications. Status describes actual evidence at C01, not the ambition of the universal compiler prompt.

## Status vocabulary

- `IMPLEMENTED_AND_VERIFIED` — implemented and executed within a stated boundary.
- `IMPLEMENTED_PARTIAL` — real implementation exists, but scope is bounded or incomplete.
- `IMPLEMENTED_UNVERIFIED` — implementation/source exists but current evidence is insufficient.
- `NOT_IMPLEMENTED` — no supported executable implementation for the feature.
- `EXPERIMENTAL` — executable experimental path without stable support claim.
- `BLOCKED` — required evidence or environment prevents qualification.
- `DEFERRED_BY_DESIGN` — intentionally postponed until prerequisites are stable.

## Current matrix

| Category | C01 status | Current implementation boundary | Canonical references | Next gate |
|---|---|---|---|---|
| Repository/toolchain | `IMPLEMENTED_AND_VERIFIED` | Locked five-package workspace builds/tests locally under declared Rust 1.100.0; isolated config needed because global Cargo config injects nightly-only flags | `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `C01_BUILD_VERIFICATION.md` | Keep pinned environment reproducible in hosted CI |
| Lexer/Unicode | `IMPLEMENTED_AND_VERIFIED` | UTF-8, NFC, XID, bilingual aliases, spans, selected confusable checks | `SPEC.md`, `grammar.ebnf`, `crates/mn-core/src/frontend/lexer.rs` | Broader Unicode security policy |
| Parser/AST | `IMPLEMENTED_PARTIAL` | Bounded expressions/functions/tensors/data/project forms | `SPEC.md`, `LANGUAGE_SPECIFICATION.md`, parser source | C02 control-flow semantics |
| Type/shape checking | `IMPLEMENTED_PARTIAL` | Scalar and positive static rank-2 tensor checks plus bounded development types | `SPEC.md`, `TYPE_SYSTEM_SPECIFICATION.md`, checker source | Define broader type/control-flow invariants |
| Reference runtime | `IMPLEMENTED_AND_VERIFIED` | Validated AST execution with depth/fuel/output/allocation bounds | `SPEC.md`, runtime source | C02 semantics and differential expansion |
| MNVM/MNBC | `IMPLEMENTED_PARTIAL` | Versioned codec/verifier/executor for bounded subset | `BYTECODE_SPECIFICATION.md`, `VM_ARCHITECTURE.md`, machine source | Broader control-flow/value support |
| Modules/project | `IMPLEMENTED_PARTIAL` | Trusted local project/module path behavior | `MODULE_SYSTEM_SPECIFICATION.md`, project source | Separate compilation and package identity |
| Generics/traits/nominal data | `IMPLEMENTED_PARTIAL` | Bounded scalar generics, local traits, restricted nominal data | `GENERICS_SPECIFICATION.md`, `TRAIT_SYSTEM_SPECIFICATION.md` | General type parameters/layout/coherence |
| Tensor/AD | `IMPLEMENTED_PARTIAL` | Rank-2 CPU `f64`; first-order pure AD subset | `TENSOR_TYPE_SYSTEM.md`, `AUTODIFF_SPECIFICATION.md` | Dynamic/N-D shapes and broader AD |
| MLIR/native CPU | `IMPLEMENTED_AND_VERIFIED` | Optional LLVM/MLIR 19.1.7 and Linux x86-64 bounded subsets | `MLIR_TOOLCHAIN_MATRIX.md`, `NATIVE_ABI_SPECIFICATION.md` | Broader lowering and target matrix |
| OpenVINO | `IMPLEMENTED_AND_VERIFIED` | Optional local SDK/model conformance, CPU/GPU enumeration, and in-process request cap 4 with regression test | `PHASE_21_1_REPORT.md`, backend source | Physical hardware, cancellation, persistent sessions, cache/distributed service semantics |
| LSP/developer tools | `IMPLEMENTED_PARTIAL` | Bounded LSP/debug paths and CLI tooling | `LSP_PROTOCOL_SUPPORT.md`, `DEBUGGER_ARCHITECTURE.md` | Multi-document/full semantic tooling |
| Standard library | `IMPLEMENTED_PARTIAL` | Small host/builtin/training surface | `STANDARD_LIBRARY_SPECIFICATION.md`, `std/` | Generic portable library contracts |
| Package/build ecosystem | `IMPLEMENTED_PARTIAL` | Local project marker/path support; no general registry | `PACKAGE_MANIFEST_SPEC.md`, `PACKAGE_SECURITY_MODEL.md` | Resolver, lockfile, provenance, signatures |
| Security/supply chain | `IMPLEMENTED_PARTIAL` | Local workflow/SBOM/fuzz/Miri/ASan/runtime gates and root/fuzz `cargo-audit 0.22.1` scans pass | `SECURITY.md`, `SECURITY_TEST_MATRIX.md`, `FINDINGS_REGISTER.json`, `C01_BUILD_VERIFICATION.md` | Hosted CI, signing, provenance, process isolation |
| Cross-platform/release | `BLOCKED` | Local cross-target checks pass for AArch64 Linux, WASI, Windows GNU, and macOS x86_64/AArch64; runtime/hosted/signing gates remain HOLD | `V1_RELEASE_READINESS.md`, `RELEASE_QUALIFICATION.md`, `C01_BUILD_VERIFICATION.md` | Hosted target execution and authenticated artifacts |
| Ownership/borrowing | `NOT_IMPLEMENTED` | Design material only; no supported ownership language | `RUNTIME_MEMORY_MODEL.md`, `DEVICE_RESOURCE_STATE_MACHINE.md` | Normative memory model and implementation |
| Async/concurrency | `NOT_IMPLEMENTED` | No complete executable language contract | `ASYNC_EXECUTION_MODEL.md`, concurrency proposals | Memory model before syntax |
| GPU hardware | `NOT_IMPLEMENTED` | No physical device qualification | `GPU_CAPABILITY_MATRIX.md`, `PORTABLE_GPU_ARCHITECTURE.md` | Backend contract plus hardware evidence |
| JIT/hybrid | `DEFERRED_BY_DESIGN` | Proposal only | `COMPILER_ARCHITECTURE.md`, `UNIFIED_ARCHITECTURE.md` | Stable interpreter/VM/native semantics |

## Release gate

```text
RELEASE GATE: HOLD
```

C01 acceptance is a development-baseline decision, not a v1.0 release decision. Use the registry for exact feature-level evidence, limitations, and acceptance criteria.
