# S01 — Migration Plan

**Commit:** `589b1c9117569dd5e32e3303ffea038369a5247c`

## Overview

A fixed‑point, three‑stage migration from Rust Stage 0 to a self‑hosted .mn compiler.

### Stage 0 (current)

- Trusted Rust compiler v0.4.0-dev.3, built with Cargo 1.100.0.
- Contains all frontend/backend code in Rust.
- Immutable artifact hash stored; used as bootstrap foundation.

### Stage 1 (.mn compiler built by Stage 0)

- Same .mn compiler source, compiled with Rust Stage 0.
- New capabilities: MBP-1 language extensions, runtime shim C calls, C‑emission backend.
- Produces `mn` binary via `clang` from emitted C source.
- `rustc`/`cargo` no longer on PATH after binary produced.

### Stage 2 (.mn compiler built by Stage 1 executable)

- The same .mn source rebuilt using the Stage 1 binary.
- Fixed‑point check: Stage 2 binary vs Stage 1 binary produce identical outputs for conformance suite.
- All Rust deps removed from PATH; only `clang`, libc, system linker remain.
- Stage 2 binary is the first self‑hosted compiler.

### Stage 3 (optional fixed‑point)

- Build again using Stage 2; compare reproducibility.
- If byte‑identical artifacts under deterministic flags, bootstrap complete.

## Milestones & deliverables

| Milestone | Target completion | Deliverable |
|-----------|-------------------|-------------|
| 1. MBP-1 language extensions added | After MN_LANGUAGE_BOOTSTRAP_GAPS implementation | `mn` binary supports Vec, match, Option/Result, map, u8 |
| 2. Runtime shim C library | After S01_RUNTIME_REQUIREMENTS | `libmn_runtime.a` |
| 3. Lexer ported to .mn | After lexer rewrites | `.mn` lexer test passes |
| 4. Parser ported to .mn | After parser rewrites | `.mn` parser test passes |
| 5. Checker ported to .mn | After checker rewrites | `.mn` checker test passes |
| 6. VM + bytecode lower ported to .mn | After VM rewrites | `.mn` VM test passes |
| 7. C emitter minimal backend | After S01_BACKEND_FEASIBILITY | `.mn` → C → `clang → mn` works |
| 8. Stage 0 → Stage 1 reproducibility | After Phase 7 | Stage 1 binary passes conformance |
| 9. Stage 2 reproducibility | After Phase 8 | Stage 2 binary identical to Stage 1 |
| 10. Rust‑independent PATH | After Phase 9 | `mn` executable runs without `rustc`/`cargo` |

## Risk mitigation

| Risk | Mitigation |
|------|------------|
| Missing language feature blocks compiler | Add feature incrementally; defer non‑essential (generics, closures) |
| C emitter insufficient for native codegen | Start with simple arithmetic + tensor ops; expand iteratively |
| Runtime shim too large / platform‑specific | Keep minimal POSIX/Win32 stub; abstract per platform |
| Stage 2 reproducibility fails | Use deterministic flags (`-Zshare-generics=y`, `RUSTFLAGS=`, no timestamps) |
| Unsafe code slips into .mn | Enforce `#[warn(unsafe_code)]` across compiler; keep unsafe in C shim only |

## Acceptance criteria

- Stage 2 compiles and executes its own source without `rustc`/`cargo` on PATH.
- Stage 2 + Stage 3 produce identical compiler conformance test results.
- All mandatory RELEASE_QUALIFICATION gates from earlier phases remain satisfied or explicitly deferred with documented residual risk.
- Final binary size ≤ 2× Rust Stage 0 binary (accounting for C runtime overhead).
- Full `.mn` conformance suite passes on Stage 2.

## Acceptance verdict

**S01 acceptance: READY** — migration plan fully specified. No implementation started yet; ready to begin S02 after user authorization.
