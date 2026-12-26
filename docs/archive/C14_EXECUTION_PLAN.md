# C14 execution plan - bounded hybrid execution

**Phase:** C14
**Objective:** qualify current reference, VM, MNBC, and optional native execution paths without fabricating a JIT.
**Baseline:** `e4317382f6de0d3ed977e97e423e6f0057152295`
**Release gate:** `HOLD`

## Scope

1. Compare valid supported fixtures across the reference interpreter, optimized MNVM, unoptimized MNVM, and verified MNBC execution.
2. Exercise English and Mongolian source paths, control flow, recursion, modules/generics where already supported, rank-2 tensor behavior, and controlled runtime/type failures.
3. Record exact status/stdout/stderr for successful paths and stable error-code parity for rejected paths.
4. Run optional Linux x86-64 native AOT parity only when the documented LLVM/MLIR toolchain is available.
5. Document JIT prerequisites and retain `runtime.jit_hybrid = DEFERRED_BY_DESIGN`.

## Out of scope

- Adding a JIT implementation or Cranelift dependency.
- Claiming tiering, hot-code detection, OSR, deoptimization, code caching, or executable-memory safety without source implementation and tests.
- Cross-platform runtime qualification, hosted CI, GPU/NPU qualification, signing, and provenance.

## Acceptance gates

- `cargo metadata --locked` succeeds.
- Workspace debug/release builds and tests succeed.
- Formatting and strict Clippy succeed.
- `c14_hybrid_conformance.py` passes its recorded supported fixtures.
- Existing C12/C13 differential evidence remains unchanged.
- Any unavailable optional toolchain is recorded as `BLOCKED` or `NOT_EXECUTED`, never `PASS`.

## Reproducible commands

Use isolated Cargo configuration when the user-global Cargo configuration injects unsupported flags:

```text
HOME=/home/arajim CARGO_HOME=/tmp/mn-cargo CARGO_TARGET_DIR=/tmp/mn-target-c14 RUSTFLAGS= RUSTC_WRAPPER=
```

Run:

```text
python3 scripts/c14_hybrid_conformance.py /tmp/mn-target-c14/release/mn --evidence verification/c14/C14_HYBRID_CONFORMANCE.json
```

For optional native parity, use the external LLVM/MLIR directory recorded in `C07_BUILD_VERIFICATION.md` and `C10_BUILD_VERIFICATION.md`; do not copy those tools into the repository.
