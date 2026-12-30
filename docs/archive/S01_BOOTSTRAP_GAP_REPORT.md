# S01 — Bootstrap Gap Report

**Commit:** `589b1c9117569dd5e32e3303ffea038369a5247c`

## What is missing before a Stage-1 .mn compiler can exist

| Gap | File where needed | Blocking compiler component |
|-----|-------------------|-----------------------------|
| Mutable dynamic arrays (`Vec<T>`) | front-end buffers, AST nodes, bytecode emitter | lexer, parser, IR |
| Ordered map / symbol table | function signatures, env resolution | checker |
| `Option<T>` / `Result<T, E>` | error returns in lexer/parser/checker | all stages |
| `match` expression | AST dispatch, enum destructure | parser, checker, codegen |
| Module import (`import`/`pub`) | multi-file compiler source | source discovery |
| File read/write | `.mn` source input, artifact output | build system, VM |
| CLI args (`argc`/`argv`) | `mn` binary entry | CLI |
| Exit codes (`exit(code)`) | compiler success/failure | CLI |
| Allocator (`alloc`/`free`) | dynamic allocation shim | runtime |
| `u8` byte type + byte buffers | bytecode encoding, file contents | runtime, emitter |

## Non-blockers (can arrive after Stage 1)

- Higher-order functions / closures / callback iterators
- Full generics (multi-param, const generics)
- `loop` keyword form
- OpenVINO / GPU / AD extensions
- LSP server
- Package manager

## Stage ordering

1. Add ordering operators (`<`, `<=`, `>`, `>=`) — foundation.
2. Add arrays + `u8` — lexer/parser buffers.
3. Add `match` — AST dispatch.
4. Add `Option`/`Result` — error paths.
5. Add map — symbol tables.
6. Add runtime shims (allocator, file IO, CLI args, exit).
7. Port lexer → parser → checker → VM → emitter to .mn.

## Source location map

- Language spec: `SPEC.md` (v0.1 + C02–C08 + N04)
- Gap details: `MN_LANGUAGE_BOOTSTRAP_GAPS.md`
- Runtime requirements: `S01_RUNTIME_REQUIREMENTS.md`
- Migration plan: `BOOTSTRAP_ARCHITECTURE.md`

## Acceptance verdict

All gaps identified; none implemented yet. S01 complete. Ready for S02 after review and user authorization.
