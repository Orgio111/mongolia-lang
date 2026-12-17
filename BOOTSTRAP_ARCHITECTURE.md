# Bootstrap Architecture (S01)

**Commit:** `589b1c9117569dd5e32e3303ffea038369a5247c`

This document merges the bootstrap language profile, runtime requirements, backend feasibility and migration plan into one document.

## Recommended architecture: C‑emission bootstrap

**Rationale:** LLVM/MLIR via C FFI works, but emitting LLVM C IR directly from .mn would require duplicating instruction selection, register allocation and lowering inside .mn before self-hosting even starts. A portable C emitter lets us bootstrap faster and keep the initial compiler small. MLIR remains an optional long-term native backend (feature-gated).

```
Stage 0 (Rust, trusted)
   |
   | builds mn v0.4.0-dev.3
   v
Stage 1 (.mn compiler built by Stage 0)
   |
   | outputs C source via new .mn emitter
   | clang compiles C source into mn binary
   v
Stage 2 (.mn compiler built by Stage 1 executable)
   |
   | outputs C source; clang compiles into mn binary
   v
Stage 3 (built by Stage 2, fixed‑point check)
```

### Stack

| Layer | Technology | Role |
|-------|------------|------|
| Source | .mn (MBP-1) | Compiler implementation |
| Emitter | .mn compiler → portable C | Stage 1 IR lowering backend |
| Assembler/linker | clang/gcc + system linker | Object/executable generation |
| Runtime | C shim (alloc/free, file IO, exit, args) | `libmn_runtime.a` |
| Stage 0 | Rust 1.100.0 | Trusted bootstrap, dropped after Stage 2 |

## S02 language profile (MBP-1) additions (from MN_LANGUAGE_BOOTSTRAP_GAPS.md)

| Gap | Portability | MBP-1 requirement |
|-----|-------------|-------------------|
| Mutable arrays/Vec | Medium | Required for lexer/parser buffers |
| `match` expression | Medium | AST dispatch |
| `Option<T>` / `Result<T, E>` | Medium | Error propagation |
| Map / symbol table | Medium | Checker, env |
| Allocator shim | Low | `alloc`/`free` via C FFI |
| File IO shim | Low | `read`/`write` via C FFI |
| CLI args / exit code | Low | `argc`/`argv` / `exit` |
| Ordering operators | Small | Sorted map, ranges |
| Module import | Medium | Multi‑file compiler source |

## S03 runtime requirements

| Component | Interface | Implementation |
|-----------|-----------|----------------|
| Memory allocator | `alloc(size, align)`, `free(ptr)` | C shim over `malloc`/`free` |
| Byte buffers | `Array<u8>` mutable index + push | .mn |
| Dynamic arrays | `Vec<T>` | .mn |
| File IO | `read(path)`, `write(path)` | C shim over POSIX/Win32 |
| Console IO | `print`, `println`, `print_err` | C shim over stdio |
| CLI args | `argv()`, `argc()` | C shim over `main(argc, argv)` |
| Exit codes | `exit(code)` | C shim over `exit()` |
| Error propagation | `Result<T,E>` via tagged enum + `match` | .mn |
| Deterministic behavior | No RNG/threads/time in bootstrap compiler | Enforced |

## S04–S09 self‑hosted compiler pieces (from .mn)

| Piece | MBP-1 features needed | Portability class |
|-------|----------------------|-------------------|
| Lexer | UTF-8, slices, arrays | A |
| Parser | recursion, match, arrays | A/B |
| AST/HIR | match, enums, generics | B |
| Type checker | map, Option/Result | B |
| MIR + lowering | arrays, match | B |
| Bytecode VM | arrays, match | B |
| C emitter | arrays, string formatting | B |
| Runtime shims | allocator, file IO, CLI args, exit | C (C code) |

## S10 backend feasibility

| Option | Feasibility | Notes |
|--------|-------------|-------|
| Direct C emission | **High** | Portable, no LLVM dependency after Stage 1 |
| LLVM C API from .mn | Medium | Needs FFI shim over LLVM C; more complex |
| MLIR C API | Medium | Feature‑gated `mlir` |
| Direct object codegen | Low | Too complex for bootstrap |

## S11 CLI/build system

Commands: `mn build`, `mn run`, `mn check`, `mn test`, `mn version`.
Build graph: discover .mn modules, compile each to IR, link via clang into executable or `.mnbc` bytecode. Incremental caching optional after Stage 2.

## Migration plan (phased)

| Phase | Description | Dependencies | Deliverable |
|-------|-------------|--------------|-------------|
| 1 | Add MBP-1 language extensions to Rust compiler | MNP gaps doc | Extended .mn syntax supported |
| 2 | Implement runtime shims (alloc, file IO, CLI args, exit) | C shim | `libmn_runtime.a` |
| 3 | Port lexer + parser to .mn | .mn arrays/match | Lexer/Parser .mn |
| 4 | Port type checker + HIR/MIR to .mn | .mn map/Option | Checker .mn |
| 5 | Port bytecode lower + VM to .mn | .mn match | VM .mn |
| 6 | Implement C emitter backend | .mn string IO | Emitter .mn |
| 7 | Stage 0 → Stage 1 → Stage 2 bootstrap | All above | Self‑hosted `mn` |
| 8 | Drop Rust/Cargo from PATH; Stage 3 reproducibility | Stage 2 | Rust‑independent `mn` |

## Acceptance criteria

- Stage 2 binary compiles its own source without `rustc`/`cargo` on PATH.
- Stage 2 + Stage 3 produce equivalent compiler behavior (differential test passes).
- Reproducible artifact hash under deterministic build conditions.
- Full v0.1 conformance suite passes with Stage 2.
- `build.rs` removed from mn-core after Stage 2 (no build scripts).
- No mandatory Rust runtime linkage in Stage 2+ binary.

## Status

**S01 acceptance:** READY — migration plan defined; language gaps listed; no implementation started yet.
