# Self-Hosting Dependency Graph (S01)

**Commit:** `589b1c9117569dd5e32e3303ffea038369a5247c`

This graph maps which Rust crates and which Mongolia features must exist to compile a Stage-1 .mn compiler that can build itself. It covers only the essential path; optional crates (LSP, training, fuzz) are excluded.

## Bootstrap build path

```
[crates/mn-core]           ← must compile first (pure Rust)
        │
        │ depends on: unicode-ident, unicode-normalization, unicode-script
        ▼
[frontend]                lexer, parser, AST, builtins
        │
        │ depends on: (no internal Rust deps beyond std)
        ▼
[engine]                  type-checker, HIR, MIR, check, run, effects
        │
        │ depends on: std (alloc, Vec, String, HashMap, Option, Result)
        ▼
[machine]                 MNVM bytecode codec, execution engine, MLIR lowering
        │
        │ depends on: llvm-sys / mlir-sys (C FFI) — kept for Stage 1, will be optional after C backend
        ▼
[machine/mlir]            MLIR ops, passes, LLVM IR emission
        │
        └─► optional: emit C code from .mn, link with clang → can remove mlir-sys after bootstrap

--- optional branches (not in bootstrap) ---
mn-cli/src/main.rs  ──► [CLI args] ──► [exit code] ──► platform shim
mn-backend-openvino/ ──► OpenVINO inference ──► OUT OF bootstrap scope
mn-lsp/ ──► LSP protocol ──► OUT OF bootstrap scope
mn-train/ ──► training ──► OUT OF bootstrap scope

## Mongolia features needed for Stage 1 compiler

| Feature | Depends on | Purpose |
|---------|------------|---------|
| `let`, `let mut` | std Vec/HashMap | Function parameters, local vars |
| Functions, recursion | std closure-unnecessary, pure recursion support | Compiler entry points |
| Scalars i64/f64/bool/string | basic ops | Type definitions |
| Tensor<f64,[M,N]> | static dimensions, matrix multiply ops | Physical model representation |
| Bilingual keyword aliases | none (compile-time) | Mixed EN/MN source |
| `if`/`else`, `for`/`in`, `while` | none (compile-time) | Control flow in compiler |
| `move` (string, Tensor) | borrow‑check visibility transfer | Ownership model |
| `match` expression (to be added) | map/enum | AST dispatch |
| Map (ordered, up to 256 entries) | symbol table | Checker function/env |
| `Option<T>`, `Result<T, E>` | error return paths | Type-safe error propagation |
| Allocator (malloc/free) | Vec/String growth | Dynamic allocation |
| File read/write | compiler source input/output | bootstrap & artifact I/O |
| CLI args (`--target`, `--release`) | argc/argv parsing | `mn` binary entry |
| Exit code (`exit`) | process termination | Compiler success/failure |

## Stage 1 compilation dependency chain (Rust → .mn → native)

```
Stage 0 Rust compiler
  compiles Stage 1 .mn compiler source
  (built with Rust 1.100.0, offline, locked deps)

Stage 1 .mn compiler
  outputs executable with C backend
  (may emit LLVM IR via C API, or C source)

Stage 1 executable
  can compile its own source using only .mn + C
  (no Rust/Cargo on PATH)

Stage 2 repeat (using Stage 1)
  verifies fixed‑point reproducibility

## C‑backend bootstrap path (after S01 extensions)

1. .mn compiler emits portable C code from IR/HIR.
2. clang generates object or executable.
3. Runtime shim provides: alloc/free, file IO, exit codes, CLI args.
4. No LLVM/MLIR shared libs needed on target.

## Verdict

- **Mandatory Rust crates for bootstrap:** only std (core alloc, Vec, String, HashMap, Option, Result).
- **Optional Rust crates:** unicode‑*, mlir‑sys, crossbeam, serde, lsp‑server, openvino, etc.
- **Once MBP-1 extensions (arrays, match, Option/Result, map, allocator, file IO, CLI args, exit) are ported to .mn**, the compiler can be rebuilt entirely in .mn using Stage 0, then Stage 1 built, then Rust dropped.
- **If C‑backend path is chosen**, mlir‑sys can remain only during Stage 0; after Stage 1 compiles with C output, it is removed from PATH.
- **Target for self‑hosting:** Stage 2 + Stage 3 reproducibility with exit code 0 on clean environment after bootstrap.

## Actions

- [ ] Add arrays, match, Option/Result, map to .mn per MN_LANGUAGE_BOOTSTRAP_GAPS.md
- [ ] Implement allocator shim in C (static library)
- [ ] Implement file‑IO shim in C
- [ ] Implement CLI args / exit code shim in C
- [ ] Port lexer, parser, checker, bytecode lower, VM to .mn
- [ ] Produce Stage 0 → Stage 1 → Stage 2 reproducible builds
- [ ] Remove all non‑std Rust deps after Stage 2
