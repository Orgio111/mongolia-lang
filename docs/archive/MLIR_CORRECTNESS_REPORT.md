# Phase 16 observable behavior

On Linux x86-64 the conformance harness emitted 23 modules twice each. It checked byte-for-byte deterministic text, ran the real upstream verifier and conversion passes, and executed the LLVM dialect result with mlir-cpu-runner. Across the corpus the exit status and stdout agreed with MNVM. Runtime errors also agreed in code and source position. The host adapter withheld earlier prints when a later instruction failed.

| Semantic boundary | Evidence |
| --- | --- |
| Scalars and calls | Eight seeded integer call fixtures, signed division, negation, all three checked integer arithmetic operations, both division traps, Boolean output and IEEE edge cases. |
| Control flow | A two-arm source match with a trapping handler executed only its selected arm. Two lower-level branch fixtures independently ran the true and false paths through comparison, Boolean operations, forward jumps and returns. |
| Matrices | The English and Mongolian 2×2 examples, a cancellation-sensitive contraction and a function returning a 2×1 value agreed with the reference. Static shape errors were rejected before MLIR emission. |
| Diagnostics | Imported source locations survived emission. An unsupported imported operation produced the module path and bilingual diagnostic. Traps carried the original byte range, including a Cyrillic source case. |
| Rejection | Invalid MIR temporary metadata, backward edges, recursion, excessive expansion, an out-of-subset conversion, a tensor beyond 16 cells, missing and wrong verifier versions, and malformed MLIR have negative coverage. |

Reproduce source tests with scripts/phase16_mlir.py and the explicit CFG differential test in MLIR_TOOLCHAIN_MATRIX.md. The recorded tests cover the admitted CPU subset. Whole-program equivalence outside these bounds and cross-platform numerical behavior remain open.
