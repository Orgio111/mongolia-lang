For 0.4.0-dev.3 use AUTODIFF_SPECIFICATION.md, AD_API_REFERENCE.md, LANGUAGE_SPECIFICATION.md, COMPILER_ARCHITECTURE.md and STANDARD_LIBRARY_SPECIFICATION.md as the implementation contract. Earlier phase reports are historical. Preserve MNBC 1 reader compatibility, verify MNBC 2 instructions at decode, and exercise both interpreters when changing a primitive.

# Contributor and AI assistant instructions

Compiler version follows Cargo.toml. Check VERSIONING.md, SPEC.md and release/ before changing package, language or distribution claims.

This repository implements a narrow v0.1 foundation. Read SPEC.md, STATUS.md and BUILD_REPORT.md.
Use the current source as the implementation evidence. Future design documents are proposals.
Do not fabricate native code generation, borrowing, package installation or GPU execution. Bounded explicit immutable `move` is supported only for local/parameter strings, rank-2 tensors, and bounded `TensorDyn` values (rank 1..=4, runtime-checked shapes); general ownership, borrowing and lifetimes remain unsupported.
Do not silently change language semantics. Maintain one canonical token and semantic path for
English and Mongolian. Preserve byte spans and NFC identifier handling. Validate before running.
Use checked integer/allocation arithmetic, ordinary Result errors and safe Rust. Do not introduce
panic-based user-input handling, todo! or unimplemented! in supported paths. Test every claimed
feature and its negative cases. Record actual build/test/fmt/clippy outcomes. Keep dependency
lockfiles and implementation docs current. Split crates only for working components.

For Phase 16 emitter changes run the feature tests and the real upstream differential suite in MLIR_TOOLCHAIN_MATRIX.md. Keep the default workspace build independent of MLIR.

For AOT changes use NATIVE_ABI_SPECIFICATION.md and run scripts/phase17_native.py against an installed LLVM 19.1.7 toolset and a feature-enabled release CLI. Keep the C trap boundary within generated C-compatible frames.

Phase 18 native CPU optimization levels, strict floating-point defaults and the optional fused matmul contract are specified in CPU_OPTIMIZATION_SPECIFICATION.md. See PHASE_18_REPORT.md for local verification and performance scope.

## Universal Language Extensions (`feat/universal-mn-overnight`)
See `SKILL.md` for bilingual `.mn` syntax rules and `docs/ARCHITECTURE_RFC.md` / `docs/DECISIONS.md` for design contracts.
New zero-dependency workspace crates: `mn-verify` (interval contracts & bounds-check elimination), `mn-ffi` (`extern "C"`, `.h`, `.wit`, `.wasm`, Python/Rust bindgen), and `mn-cache` (canonical HIR SHA-256 content-addressed cache).
Preserve MNBC 1..=17 compatibility; new universal types and builtins use MNBC 18 and must pass both AST interpreter and bytecode VM tests.

