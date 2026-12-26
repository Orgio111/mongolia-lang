# Self-Hosting Source Audit — Mongolia (S01)

**Commit:** `589b1c9117569dd5e32e3303ffea038369a5247c` (HEAD, main)
**Date:** 2026-12-15
**Workspace version:** 0.4.0-dev.3

## Repository structure (relevant source only)

```
mongolia-lang/
├── Cargo.toml (workspace, 5 crates)
├── rust-toolchain.toml (1.100.0, minimal + rustfmt + clippy)
├── crates/
│   ├── mn-core/       # Core compiler: lexer, parser, type-check, HIR, MIR, VM, runtime
│   ├── mn-cli/        # CLI binary `mn`, MLIR/native backend stubs
│   ├── mn-train/      # Training pipeline (data, model, optim, nexus)
│   ├── mn-lsp/        # Language server protocol
│   └── mn-backend-openvino/  # OpenVINO inference CLI (optional)
├── std/               # Mongolia standard library (.mn)
├── examples/          # Conformance .mn programs
├── benchmarks/        # Microbenchmarks
├── fuzz/              # Fuzz targets and seeds
├── tools/             # Python/C++ tooling (OpenVINO, CUDA workers)
├── scripts/           # Build, release, security scripts
├── verification/      # Signed candidate evidence
└── docs/              # Specifications
```

## Crate inventory (Rust source only, excluding tests)

| Crate | Files | Lines | Key modules |
|-------|-------|-------|-------------|
| mn-core | 33 | ~15.5k | frontend (lexer, parser, AST), engine (checker, HIR, MIR, machine/VM), tensor, autodiff, SIMD, device |
| mn-cli | 7 | ~2.3k | main, native backend, project scaffolding, MLIR bridge |
| mn-train | 7 | ~1.7k | dataset, model, optim, nexus, post-train |
| mn-lsp | 2 | ~0.5k | LSP server |
| mn-backend-openvino | 3 | ~0.2k | OpenVINO FFI, CLI `mn-infer` |

**Total non-test Rust source:** ~20k LOC across 52 files.

## Existing Mongolia source

| Location | Files | Lines | Purpose |
|----------|-------|-------|---------|
| std/ | 13 | ~1.0k | Core, math, tensor, neural net, AI, hardware |
| examples/ | 29 | ~0.4k | Conformance programs (scalar, control flow, matmul, functions, mixed EN/MN) |
| benchmarks/ | 2 | ~0.1k | matmul, frontend |
| fuzz/seeds/ | 16 | ~0.1k | Lexer/parser/runtime seeds |

**Total .mn source:** ~1.6k LOC across 60 files.

## Feature classification per SPEC.md v0.1 + extensions

| Feature | Status | Rust module |
|---------|--------|-------------|
| UTF-8 lexer, XID identifiers, NFC | Implemented | frontend/lexer.rs |
| Bilingual keywords (EN/MN) | Implemented | frontend/lexer.rs, parser.rs |
| Scalar types i64, f64, bool, string, unit | Implemented | frontend/data.rs, engine/checker.rs |
| Rank-2 Tensor<f64> | Implemented | frontend/data.rs, engine/tensor.rs |
| Immutable `let`, bounded `let mut` (N04) | Implemented | frontend/parser.rs, engine/checker.rs |
| Assignment `=` (N04) | Implemented | frontend/parser.rs, engine/checker.rs |
| `move x` for string/Tensor (C05) | Implemented | frontend/parser.rs, engine/checker.rs |
| Functions, recursion, return | Implemented | frontend/parser.rs, engine/checker.rs |
| If/else, for-in, while (N04) | Implemented | frontend/parser.rs, engine/checker.rs |
| break/continue | Implemented | frontend/parser.rs, engine/checker.rs |
| Struct/enum/trait/impl (C03 bounded) | Implemented | frontend/nominal.rs, parser.rs |
| Generic nominal types (1 type param, ≤16 fields) | Implemented | frontend/nominal.rs |
| AD first-order unary (grad) | Implemented | frontend/ad.rs, engine/autodiff/ |
| MNVM bytecode (MNBC v10) | Implemented | engine/machine/codec.rs, execute.rs, lower.rs |
| MLIR lowering (bounded) | Implemented | engine/machine/mlir/ops.rs |
| Native LLVM backend (stub) | Partial | mn-cli/src/native/ |
| OpenVINO inference | Optional (feature `sdk`) | mn-backend-openvino/ |
| LSP server | Implemented | mn-lsp/ |
| Package manager (mn.toml/mn.lock) | Partial | mn-cli/src/project.rs |

## Rust dependencies (Cargo.lock, workspace)

Key transitive deps (locked):
- unicode-ident, unicode-normalization, unicode-script (identifier policy)
- crossbeam-channel (LSP)
- serde_json, lsp-server (LSP)
- openvino (optional feature `sdk`)
- mlir-sys (feature `mlir`)

## Unsafe boundary inventory

| Module | Unsafe operations | Scope |
|--------|-------------------|-------|
| mn-core/src/simd.rs | SIMD intrinsics (`std::arch::x86_64`) | `#[allow(unsafe_code)]` module-only |
| mn-backend-openvino/ | FFI to OpenVINO C API | Feature-gated, separate crate |
| mn-cli/src/native/ | MLIR/LLVM C API via mlir-sys | Feature-gated |

All other crates forbid unsafe (`#![warn(unsafe_code)]`).

## Build & test baseline (current)

```sh
# Locked, offline, Rust 1.100.0
cargo build --workspace --locked
cargo test --workspace --locked
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
```

All PASS at this commit.

## Classification of Rust modules for porting (S01 step 10)

| Category | Modules | Portability to .mn (MBP-1) |
|----------|---------|----------------------------|
| A — Directly portable | lexer, parser, AST, diagnostics, data types, span, token, error codes, builtin table | High — pure data transformation, no IO |
| B — Portable after language extensions | checker (type inference, unification), HIR, MIR, lowering, autodiff rules, shape inference | Need generics, Option/Result, maps, recursive functions, memory allocator |
| C — Requires runtime/FFI | SIMD intrinsics, OpenVINO FFI, MLIR/LLVM C API, file IO, CLI args, process exit | Need platform shim (C or .mn FFI) |
| D — Native backend improvements | MLIR lowering, native codegen, register allocation | Can defer; C backend acceptable for bootstrap |
| E — Optional Rust-only | LSP server, training pipeline, fuzz harness, benchmarks | Not required for self-hosted compiler |
| F — External deps | unicode-* crates, crossbeam, serde, lsp-server, openvino | Keep as external native libs; no Rust dependency after bootstrap |

## Existing tests

- Unit: crates/mn-core/tests/*.rs (26 files, ~4.2k LOC)
- Integration: mn-cli/tests/*.rs (3 files)
- Fuzz: 4 targets (lexer, parser, runtime, project) in fuzz/
- Conformance: examples/*.mn run by test harness

## Immediate blockers for bootstrap

1. **No map/hash table in .mn** — checker uses `HashMap` extensively for symbol tables, signatures.
2. **No Option/Result in .mn** — error propagation via exceptions/return codes only.
3. **No dynamic allocation API in .mn** — `Vec`, `String`, `Box` missing.
4. **No module system in .mn** — `import`/`pub` reserved, single-file programs only.
5. **No generics in .mn** — current nominal generics limited to 1 type parameter, 16 fields.
6. **No file IO in .mn** — compiler needs to read source, write bytecode/object.
7. **No CLI argument parsing in .mn** — `mn` binary needs args.
8. **No process exit codes in .mn** — runtime needs `std::process::ExitCode` equivalent.
9. **No allocator in .mn** — need `malloc`/`free` shim.

## Verdict

**MBP-1** (Bootstrap Language Profile) must add: mutable arrays/vectors, maps, Option/Result, file IO, CLI args, allocator shim, module imports, and basic generics. The existing v0.1 + N04 + C03 + C05 covers control flow, scalars, tensors, and nominal types — a good base.

Recommended bootstrap backend: **C emission** (via MLIR C API or direct C codegen) because:
- LLVM/MLIR via C API is stable, no Rust.
- C compiler universally available.
- Avoids porting register allocator, instruction selector to .mn first.

The Rust compiler (Stage 0) is retained as immutable bootstrap artifact.
