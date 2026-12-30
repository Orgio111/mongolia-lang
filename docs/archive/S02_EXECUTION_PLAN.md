# S02 — Execution Plan (not yet authorized)

**Commit:** `589b1c9117569dd5e32e3303ffea038369a5247c`

## S02 scope

Implement MBP-1 bootstrap language profile and port compiler pipeline pieces to .mn as defined in the migration plan. Do not start until user explicitly authorizes S02.

## Planned phases within S02

| Phase | Description | Key output |
|-------|-------------|------------|
| S02‑1 | Add ordering operators (`<`, `<=`, `>`, `>=`) to .mn front‑end | MBP‑1 syntax accepted |
| S02‑2 | Add mutable arrays (`Vec<T>`) and `u8` byte type | lexer/parser buffers, dynamic vector |
| S02‑3 | Add `match` expression with exhaustiveness | AST dispatch |
| S02‑4 | Add `Option<T>` / `Result<T, E>` tagged enums | error propagation |
| S02‑5 | Add ordered map / symbol table | checker env |
| S02‑6 | Implement allocator shim C library (`libmn_runtime.a`) | `alloc`/`free` |
| S02‑7 | Implement file IO shim (read/write/exit/args/print) | C FFI primitives |
| S02‑8 | Port lexer to .mn | `.mn` lexer passes conformance |
| S02‑9 | Port parser to .mn | `.mn` parser passes conformance |
| S02‑10 | Port checker + HIR/MIR to .mn | `.mn` checker passes conformance |
| S02‑11 | Port bytecode lower + VM to .mn | `.mn` VM test passes |
| S02‑12 | Implement minimal C emitter backend | `.mn → C → clang → mn` executable |
| S02‑13 | Stage 0 → Stage 1 reproducibility | Stage 1 binary conformance |
| S02‑14 | Stage 2 reproducibility check | Stage 2 binary matches Stage 1 |

## Acceptance per phase

Each phase must report PASS/FAIL with:
- exact source files
- test commands
- exit codes
- actual outputs
- reproducibility notes

If any phase reports FAIL or BLOCKED, pause and resolve before continuing.

## Not yet authorized

This plan is a roadmap; **S02 must not start until**:

```
EXECUTE SELF-HOSTING PHASE S02
```

is given by the user, after S01 acceptance confirmation.
