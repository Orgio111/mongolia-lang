# S01 — Backend Feasibility (Bootstrap)

**Commit:** `589b1c9117569dd5e32e3303ffea038369a5247c`

## Goal

Determine minimal native backend required for a self-hosted compiler that emits code without Rust/Cargo.

## Options evaluated

| Backend | Feasibility | Effort | Notes |
|---------|-------------|--------|-------|
| Direct C emission from .mn IR | **High** | ~1.5k lines .mn + 2k C stub | Emit portable C; compile with any C compiler. No LLVM shared lib needed after Stage 1. |
| LLVM C API from .mn | Medium | ~800 lines .mn + FFI boilerplate | Needs mlir-sys / llvm-sys during Stage 1; can drop after C emitter stabilises. |
| Direct MLIR IR emission | Medium | Same as C API but higher-level. Still needs mlir libs. |
| Native object codegen | Low | Requires full codegen pipeline (ISel, register alloc) — defer to Stage 2+. |
| Crankelift JIT | Low | Same as above; not yet evaluated. |

## Recommended: C‑emission bootstrap path (from BOOTSTRAP_ARCHITECTURE.md)

```
Stage 0 Rust compiler → compiles .mn Stage 1 compiler
Stage 1 .mn compiler emits C source (lowered IR + runtime calls)
clang compiles C source → Stage 1 executable binary
Stage 1 executable compiles its own .mn source → Stage 2
Stage 2 → Stage 3 reproducibility check
```

### C emitter output skeleton

```
.global mn_main
.type mn_main, @function
mn_main:
    ; prologue
    call mn_runtime_alloc   ; allocate initial heap
    ; lowered IR: function body, control flow, tensor ops as calls
    ; tensor ops: mn_tensor_matmul, mn_tensor_add, etc.
    ; exit via mn_runtime_exit
    ret
```

### Compiler stages producing C

1. **Lower HIR → C IR**: basic blocks, phi nodes → C labels + jumps.
2. **Lower MIR → C calls**: each MIR instruction maps to a C function call (or inline arithmetic).
3. **Insert runtime calls**: alloc, read, write, exit, print via mn_runtime_*.
4. **Emit tensor ops**: call helper functions `mn_tensor_*` that operate on flat arrays.
5. **Emit string formatting**: `mn_snprintf`, etc.
6. **Emit prologue/epilogue**: stack frame, saved registers, return address.

### Why C beats LLVM C API for bootstrap

- No LLVM shared library required on target.
- clang universally available; MSVC/GCC also work.
- Emitting LLVM IR from .mn would require register allocation, ISel, — huge effort before self-hosting even starts.
- C emitter can be minimal and iteratively expanded.

### Timeline

| Milestone | Target |
|-----------|--------|
| MBP-1 language extensions (arrays, match, Option/Result, map) | Phase 1 |
| Runtime shim (allocator, file IO, CLI args, exit) | Phase 2 |
| Lexer + parser ported to .mn | Phase 3 |
| Type checker + HIR/MIR ported to .mn | Phase 4 |
| Bytecode lower + VM ported to .mn | Phase 5 |
| C emitter backend (minimal) | Phase 6 |
| Stage 0 → Stage 1 → Stage 2 reproducibility | Phase 7 |
| Drop Rust/Cargo from PATH; Stage 3 | Phase 8 |

## Acceptance verdict

- C‑emission backend is the minimal viable path to bootstrap.
- After Stage 2, only the C shim remains as non-.mn dependency.
- MLIR/LLVM C API can be kept as optional long‑term backend, but not required for Stage 1/2.
