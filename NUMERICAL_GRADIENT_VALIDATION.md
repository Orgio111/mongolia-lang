# Phase 14 numerical acceptance

Run `python3 scripts/phase14_gradients.py /absolute/path/to/mn` from any directory. The runner uses Python's standard library and a fresh temporary project directory. Compilation, verification and execution use the supplied binary.

| Contract | Independent check |
|---|---|
| Scalar arithmetic, negation, repeated operands and crossing a function boundary | Compare primal and derivative with a closed-form rational function. Draw 24 inputs and seeds from Python's MT19937 initialized with 14003, away from poles. Compare grad with centered differences, JVP with the directional derivative, and VJP with the seeded derivative. |
| Rectangular matmul, transpose, reduction and repeated tensor use | For a two-by-three input and a three-by-two weight matrix compute sums of squares in Python row-major loops. Compare each input gradient with both the direct analytic derivative and a centered difference of the independently implemented scalar loss. |
| Tensor outputs, constructors and projection seeds | Check a sparse/rectangular map's tangent and pullback; check the dot-product identity for independent input/output directions. Test differentiating a matrix on each side of matmul. |
| Shape and domain edges | Exercise singleton tensors, constant functions, disconnected inputs and repeated uses. Require a diagnostic for zero dimensions, a non-real target or seed, a side effect in the call graph, recursion and nested differentiation. Smooth-oracle comparisons use finite values. |
| Language and storage | Execute English and Mongolian examples. Compare interpreter, optimized VM and unoptimized VM output byte for byte. Compile each positive case with and without optimization, verify both images and compare their execution with the reference interpreter. |
| Compile-time resource bounds | A compact source with exponentially expanding pure calls must fail within the subprocess timeout. |

Central differences use `h = 1e-5 * max(1, abs(x))` per coordinate. Compare double-precision closed forms with relative and absolute tolerances of 2e-12. Finite differences use 2e-7 for both. A failing comparison identifies the case, coordinate, actual value and independent reference. The finite-difference reference uses the Python primal, independent of both Mongolia gradient paths. The tests cover fixed shapes and smooth inputs in the specified domains.

The Linux release run with seed 14003 measured maximum absolute centered-difference errors of 3.18739e-09 on the scalar cases and 2.00775e-10 on the rectangular tensor. The analytic, adjoint-identity and backend checks passed. Raw output is in verification/phase14/check-06.log.
