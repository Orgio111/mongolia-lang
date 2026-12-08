# Phase 16 · Verified MIR to MLIR

**Decision.** The bounded CPU lowering passes the local Phase 16 engineering gate. The development version is 0.4.0-dev.1 on phase-16-mlir. Its parent is the Phase 15 commit 0e3ba87dc9e8d9e2c931b4ee9d171755211d1824. Phase 15's interpreter, MNVM, native gradients, training and checkpoint replay are included in the regression suite.

| Deliverable | Verified result |
| --- | --- |
| MIR legality and lowering | The optional emitter consumes verified MIR, represents locals as SSA, lowers checked scalar arithmetic and functions, handles acyclic branches and integer-payload matches, and emits ordered products for small rank-two binary64 matrices. |
| Verification boundary | mn emit-mlir verifies the entire module using LLVM/MLIR 19.1.7 before returning IR. Source locations include imported modules. The default build requires only the original Rust dependencies. |
| Numerical and error behavior | 23 modules were emitted deterministically and executed with the MLIR CPU runner. MNVM and the runner agreed on output, status and the tested runtime error codes and locations. Both explicit MIR branch paths were also compared. |
| Performance | Three source fixtures were measured against Phase 15 on the same CPU. PERFORMANCE_COMPARISON.md separates frontend checks, verified emission and further dialect conversion. |
| Distribution | The optional toolchain was exercised locally on Linux x86-64. The documented CLI output is MLIR text. Native linking and public distribution remain future work. |

Read MLIR_INTEGRATION_ARCHITECTURE.md, MIR_TO_MLIR_LOWERING.md, DIALECT_AND_PASS_POLICY.md, MLIR_TOOLCHAIN_MATRIX.md and MLIR_CORRECTNESS_REPORT.md for the implementation contract and reproduction commands. TEST_VERIFICATION_REPORT.md links command-level evidence.

## Review and rollback

Compare the named parent and phase-16-mlir with git diff. The new code lives in the optional machine/mlir module and CLI verifier adapter. The separate test runtime and scripts exercise the real toolchain. There is no change to the MNBC format. Disable the mlir Cargo feature to omit this backend. Use a separate checkout of the Phase 15 commit to restore that toolchain exactly. PHASE_17_EXECUTION_PLAN.md scopes the CPU ABI, object generation and linking work.
