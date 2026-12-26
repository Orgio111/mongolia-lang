# Phase 16 dialect and pass policy

The source module uses builtin, func, arith, cf, scf and vector. The layout of a rank-two value is known from typed MIR. A small fixed vector keeps the compiler independent of buffer lifetimes and a descriptor ABI. The row-major flat index is row × columns + column. The numeric type remains binary64 through the entire contraction. Tensor, linalg and memref are candidates when larger or dynamic shapes justify a bufferization and aliasing contract. Phase 16 adds no custom dialect.

1. Verify typed MIR. Check the reachability, type, resource and opcode constraints in MIR_TO_MLIR_LOWERING.md. The raw module uses SSA operands for all temporaries and each function's arguments.
2. Run mlir-opt 19.1.7 with --verify-each on the whole module. The CLI returns the original deterministic text with locations once verification succeeds.
3. In the conformance harness lower SCF to CF, vector to LLVM, arith to LLVM, func to LLVM and CF to LLVM in that order. Reconcile unrealized casts last. Keep --verify-each enabled and preserve debug locations for execution tests. Reject failed conversions, residual unrealized casts and modules that the CPU runner cannot execute.
4. Run the module in a separate MLIR CPU runner process and compare it with MNVM. Checked integer guards report division by zero and overflow before an invalid machine division. Whole-program output is committed after a successful return from entry.

The harness uses upstream conversion passes without fast-math, contraction, reassociation, tiling or parallel reductions. The local tests exercise cancellation, signed zero, infinities and NaN output. The public interface ends at verified high-level IR. The CPU runner is the numerical oracle's execution vehicle; linking distributable objects requires the next phase.

Dialect definitions and pass reference: [arith](https://mlir.llvm.org/docs/Dialects/ArithOps/), [vector](https://mlir.llvm.org/docs/Dialects/Vector/) and [passes](https://mlir.llvm.org/docs/Passes/). The versioned tests determine the admitted syntax.
