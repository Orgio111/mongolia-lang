# MN Language Bootstrap Gaps (S01)

**Commit:** `589b1c9117569dd5e32e3303ffea038369a5247c`

## Current language (v0.1 + C02–C08 + N04) supports

- Scalar types: i64, f64, bool, string, unit
- Rank-2 Tensor<f64,[M,N]> with static shape
- Bounded nominal records (struct/enum/trait/impl, 1 generic param, ≤16 fields)
- Immutable `let`, bounded `let mut` with assignment
- Bounded explicit `move` (string, Tensor)
- If/else, for-in, while, break/continue
- Functions, recursion, static type checking
- Bilingual English/Mongolian keywords

## Gaps for self-hosted compiler (MBP-1)

| # | Missing feature | Required for | Estimated scope | Notes |
|---|----------------|--------------|-----------------|-------|
| 1 | Mutable dynamic array (`Vec<T>`) | Lexer token buffer, parser AST, HIR, MIR, bytecode emitter | Medium | Needs allocator API, capacity growth, bounds check |
| 2 | Map / symbol table | Checker symbol resolution, function signatures, enum variant dispatch | Medium | Deterministic ordered map (e.g. sorted vector or hash) sufficient |
| 3 | `Option<T>` / `Result<T, E>` | Error propagation in lexer, parser, checker, codegen | Medium | Can use tagged enum + `match` |
| 4 | Module import (`import`/`pub`) | Multi-file compiler source, namespace resolution | Medium | Currently single-file; `import`/`pub` reserved |
| 5 | File IO (read/write) | Read .mn source, write bytecode/C/object | Small | Platform shim: `open`, `read`, `write`, `close` |
| 6 | Command-line args | `mn` CLI entrypoint | Small | Platform shim: `argc`, `argv` |
| 7 | Exit codes | Compiler success/failure signaling | Small | Platform shim: `exit(code)` |
| 8 | Allocator interface | All dynamic data | Medium | Platform shim: `alloc(size, align) -> ptr`, `free(ptr)` |
| 9 | Byte arrays / buffers | File content, bytecode serialization | Small | `Array<u8>` with mutable indexing |
| 10 | Recursive data structures | AST, HIR expressions | Medium | Needs indirection (Box/reference or tagged enum) |
| 11 | Pattern matching (`match`) | AST dispatch, enum destructuring | Medium | Currently only `if`/`else`; bounded enum exists but no match |
| 12 | Higher-order functions / callbacks | Iterator helpers (map, filter) | Low | Can defer; not strictly required for MBP-1 |
| 13 | Better numeric types (u8, u32, i32) | Bytecode encoding, spans, indices | Medium | Currently only i64; need i32/u32 for compact encodings |
| 14 | Ordering on scalars (`<`, `<=`, `>`, `>=`) | Binary search, sorted map, range loops | Small | C08 added ordering; verify current support |
| 15 | Static strings / string literals | Error messages, diagnostics | Low | Already have string type |
| 16 | Bit operations | Bytecode encoding, hashing | Low | Can defer |

## Non-gaps (already sufficient)

- UTF-8 string handling
- Function calls, recursion
- Control flow (if, for, while, break, continue)
- Variable assignment (`let mut`)
- Multi-field structs with generic type parameter
- Enum variants
- Diagnostics with spans

## Recommended MBP-1 extension order

1. **G1**: Ordering (`<`, `<=`, `>`, `>=`) on i64/f64 — foundation for everything else.
2. **G2**: Mutable arrays (`Vec<T>`) — tokens, AST nodes, bytecode.
3. **G3**: Tagged `match` expression — AST dispatch, enum destructure.
4. **G4**: Recursive enum via indirection — AST tree.
5. **G5**: `Option<T>` — error handling without exceptions.
6. **G6**: Map (ordered) — symbol tables.
7. **G7**: Byte buffer, `u8` type — serialization.
8. **G8**: Allocator shim (C FFI) — `alloc`/`free`.
9. **G9**: File IO shim — read/write.
10. **G10**: Module import — multi-file compiler.

## Estimated effort

| Item | Est. lines of Rust | Est. lines of .mn equivalent | Risk |
|------|--------------------|-----------------------------|------|
| Lexer | 450 | ~600 | Low |
| Parser | 900 | ~1200 | Low |
| AST + types | 400 | ~500 | Low |
| Checker | 500 | ~700 | Medium |
| HIR lowering | 300 | ~400 | Low |
| MIR + lowering | 400 | ~600 | Medium |
| Bytecode emit | 200 | ~300 | Low |
| VM | 600 | ~800 | Medium |
| Symbol table / map | N/A | ~200 | Medium |
| Allocator shim | N/A | ~50 C | Low |
| File IO shim | N/A | ~30 C | Low |
| CLI | 150 | ~200 | Low |

**Total:** ~5.5k–6.5k lines of .mn for a self-hosted lexer+parser+checker+bytecode VM, not including native codegen. Native C-emission backend: additional ~1.5k–2k lines of .mn.
