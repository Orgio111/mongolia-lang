# C07 Execution Plan — Bounded Native Compiler Completion

**Phase:** C07
**Scope:** C07-R1, native CPU AOT hardening and qualification
**Verification baseline before C07 changes:** `d33bccdd1bbb13085d8e2795e3b03a4cd760baaa`
**Branch:** `security-remediation-20261209`
**Workspace:** `0.4.0-dev.3`
**Release gate:** `HOLD`

## Decision boundary

The current executable native backend is an optional Linux x86-64 GNU path. C07 qualifies and hardens that existing path; it does not claim completion of the long-term native compiler architecture.

The accepted pipeline is:

```text
validated source
  -> typed MIR
  -> bounded MLIR
  -> LLVM dialect/bitcode
  -> position-independent x86-64 object
  -> embedded C/Rust runtime bridge
  -> Linux ELF PIE
```

The external LLVM/MLIR 19.1.7 tools and the Rust 1.100.0 toolchain remain explicit prerequisites and are not repository binaries.

## Included

1. Keep default builds independent of MLIR and native AOT.
2. Preserve reference/MNVM semantics while emitting the bounded native subset.
3. Report cross-CFG local reads as source-level `E_MLIR` diagnostics instead of leaking an internal `E_BYTECODE` error.
4. Make `MN_MLIR_OPT` an explicit native-build override for `mlir-opt`, with version validation and precedence over `MN_MLIR_TOOLS` for that tool.
5. Preserve the C trap/ABI boundary and distinguish allocation/output failures from the underlying stdout error.
6. Verify negative paths, staging cleanup, output collision handling, deterministic ELF output, standalone execution, toolchain absence/version errors, and stdout-failure parity.
7. Record actual feature-enabled build, MLIR differential, native AOT, Rust test, Clippy, and workspace regression evidence.

## Deferred by design

- General native lowering for loops, back edges, heap values, strings, collections, and arbitrary standard-library calls.
- SSA block arguments or equivalent transport for locals crossing CFG edges.
- Native lowering for C03 multi-field records and arbitrary algebraic data.
- Public/stable user FFI, shared-library generation, callbacks, async/native resource ownership, and unwinding across generated frames.
- Cross-platform native runtime qualification, GPU lowering, JIT/hybrid execution, and hosted CI execution.

## Acceptance gates

- Feature-enabled release CLI builds with the declared toolchain and pinned external tools.
- Phase 16 MLIR runner differential passes with the new CFG rejection case.
- Phase 17 native differential passes all qualified optimization levels and the new tool/stdout failure cases.
- Focused feature tests, strict Clippy, formatting, and default workspace regression pass.
- Documentation and machine-readable feature status describe the bounded scope and residual risks.
- Release remains `HOLD` for hosted CI, cross-platform runtime, hardware, signing, and provenance gates.
