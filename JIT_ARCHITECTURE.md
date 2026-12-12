# JIT and hybrid execution contract

**Status:** `DEFERRED_BY_DESIGN`
**Phase:** C14
**Release scope:** not part of the supported v0.4.0-dev.3 baseline

## Current executable paths

Mongolia currently has these executable paths:

- reference interpreter;
- MNVM optimized execution;
- MNVM `--no-opt` execution;
- verified MNBC compilation and execution;
- optional bounded Linux x86-64 MLIR/native AOT;
- optional device workers documented by their own phase contracts.

C14 qualifies semantic parity between the supported host paths. This is hybrid execution qualification, not JIT qualification.

## Explicit non-claims

The repository has no executable JIT, Cranelift backend, tiered compiler, hot-function detector, runtime code cache, OSR path, deoptimizer, or writable-to-executable code path. C14 does not claim any of these features, their performance, or their security.

## Future JIT contract

A future JIT may be admitted only after a separate implementation and security review establishes:

1. a stable typed MIR/SSA boundary and a versioned native ABI;
2. a measured workload where interpretation, MNVM, or bounded AOT is insufficient;
3. capability-based code generation with W^X transitions and no simultaneous writable/executable mapping;
4. cache keys containing compiler version, source/module identity, target, ABI, optimization policy, feature set, and relevant runtime guards;
5. checked guards for types, shapes, effects, and assumptions used by specialized code;
6. deoptimization or rejection behavior that preserves reference semantics when a guard fails;
7. bounded compilation time, memory, cache size, and generated-code lifetime;
8. deterministic invalidation and cleanup on process shutdown or failed compilation;
9. interpreter/VM differential tests, native ABI tests, sanitizer coverage, and hostile-input tests;
10. reproducible warm-up, steady-state, invalidation, and failure measurements.

Cranelift, LLVM JIT, executable-memory APIs, and cache persistence remain optional design choices until these gates are implemented and reviewed. No empty backend crate should be created to represent this future work.

## C14 acceptance boundary

C14 is accepted only for the bounded hybrid baseline when interpreter, optimized VM, unoptimized VM, and MNBC agree for the recorded supported fixtures. Native AOT evidence remains optional and separately bounded by the C07/C10 contracts. JIT status remains `DEFERRED_BY_DESIGN` until an executable implementation exists.
