# CPU optimization contract · 0.4.0-dev.3

This change starts at 81ae3333374b83a114a634621b7cdf10c94660e3. The language, MNBC formats, tensor admission limits and native calling convention continue from Phase 17. The native target remains the optional mlir build for x86_64-unknown-linux-gnu. Existing bytecode and interpreter commands retain their execution paths.

| Native setting | Mapping |
| --- | --- |
| No setting, or --profile release | O2 |
| --profile debug | O0 |
| --opt-level 0, 1, 2 or 3 | Explicit level for LLVM IR, machine code, C bridge and Rust launcher |

Each invocation accepts one level or profile. The driver verifies after MLIR passes, translates to LLVM IR and runs LLVM 19.1.7 opt with verify,default&lt;On&gt;,verify, then llc at the same level with baseline x86-64, PIC and disabled contraction. O0 selects the minimal upstream pipeline. O1 through O3 select LLVM's respective standard optimization pipelines. The upstream policies control inlining, constant propagation, dead-code elimination, loop optimization and vectorization subject to IR legality and profitability. A pass can legitimately leave a module unchanged. Mongolia's acyclic source subset admits no native general loops. The matmul loops belong to the C runtime. Checked integer trap calls and output calls remain observable. Source offsets in trap operands survive optimization.

Strict binary64 matmul starts each element at +0.0 and visits k in ascending order, with a separately rounded multiply and add. The fixed four-column path is selected when both the inner dimension and column count are four. It accumulates independent columns together, permits identical input buffers, and writes into disjoint output. The remaining shapes use the original loop order. Positive dimensions and all three buffer sizes are verified before native emission. See SIMD_TARGET_MATRIX.md for dispatch.

An explicit native build flag, `--fast-math contract-matmul`, selects a single correctly rounded fma(left,right,sum) at each matmul step. This is a per-artifact alternative numerical contract. It can change results, including overflow or cancellation. For example (-1) + (1 + 2^-27)(1 - 2^-27) gives +0 in strict mode and -2^-54 with fusion. Scalar arithmetic, integer traps, NaN handling elsewhere, and the interpreter and VM remain strict. The flag does not enable finite-only assumptions, reassociation, FTZ/DAZ, global fast-math, or ISA-specific FMA requirements. Strict builds use no tolerance for finite output differences or signed zero. NaN payload identity is unspecified.

Each native build uses a new staging directory. No default persistent compilation cache is introduced. For private cache and profile experiments see PGO_LTO_GUIDE.md. The distribution policy keeps both language semantics and public CPU requirements stable across O levels.
