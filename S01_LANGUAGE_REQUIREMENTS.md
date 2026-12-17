# S01 — Language Requirements (MBP-1 Bootstrap Profile)

**Commit:** `589b1c9117569dd5e32e3303ffea038369a5247c`

## Already supported (from SPEC.md v0.1 + extensions)

- Functions, recursion, static return analysis
- If/else, for/in, while, break/continue
- Immutable `let`, bounded `let mut`, assignment
- Scalars: i64, f64, bool, string, unit
- Rank-2 `Tensor<f64,[M,N]>`
- Bounded nominal types: struct/enum/trait/impl (1 generic param, ≤16 fields)
- Bounded explicit `move` (string, Tensor)
- Ordering operators `<`, `<=`, `>`, `>=` (C08)
- UTF-8 source, XID identifiers, NFC normalization
- Bilingual English/Mongolian keywords

## Required additions (MBP-1) — must exist before Stage-1 compiler

| ID | Requirement | Compiler use |
|----|-------------|--------------|
| L1 | Mutable dynamic array (`Vec<T>` / `Array<T>`) with push/index | lexer tokens, AST nodes, HIR/MIR buffers |
| L2 | `match` expression with exhaustiveness on enums | AST dispatch, enum destructure |
| L3 | `Option<T>` / `Result<T, E>` tagged enums | error propagation |
| L4 | Ordered map (deterministic iteration) | symbol tables, scope env |
| L5 | `u8` type + mutable byte buffers | file contents, bytecode serialization |
| L6 | Module imports (`import` / `pub`) | multi-file compiler source |

## Runtime interface required by language

| ID | Requirement | Compiler use |
|----|-------------|--------------|
| R1 | Allocator: `alloc(size, align)`, `free(ptr)` | all dynamic allocation |
| R2 | File: `read(path)`, `write(path)` | source input, artifact output |
| R3 | CLI: `argv()`, `argc()` | `mn` entry |
| R4 | Exit: `exit(code)` | success/failure signaling |
| R5 | Console: `print`, `println`, `print_err` | diagnostics |

## Priority order

1. L1 + L2 + L3 (core compiler data structures)
2. R1 + R2 + R4 (allocator + IO shim)
3. L4 + L5 (symbol tables + serialization)
4. L6 + R3 (multi-file + CLI)

## Verification

Each addition gets executable conformance tests run through both Rust and .mn implementations.

See `MN_LANGUAGE_BOOTSTRAP_GAPS.md` for full gap matrix and effort estimates.
