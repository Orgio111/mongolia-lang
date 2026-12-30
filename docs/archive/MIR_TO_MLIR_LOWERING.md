# MIR legality and observable behavior

Start from a validated, closed program with a unit entry. Verify every MIR function, then lower only functions reachable through calls or either match arm from entry. Traverse all blocks in each retained function and preserve function, block and evaluation order. Local bindings and temporary windows map to typed SSA values within the block that defines them. At block entries only function parameters remain available; a local read that crosses a CFG edge is rejected with a source-level E_MLIR diagnostic until block arguments or equivalent SSA transport is implemented.

| MIR family | Lowering |
| --- | --- |
| i64, f64, bool constants, local read/bind/drop | Exact integer/float bits or SSA aliases. Unit uses an internal false i1 value. |
| Scalar arithmetic | Strict binary64 ops with no fast-math attributes. Signed add/subtract/multiply and negation use i128 intermediates, narrow and sign-extend to check representability. Integer division checks zero and MIN/-1 before divsi. |
| Numeric comparisons and Boolean operators | Signed integer or ordered float comparison. Boolean conjunction and complement operate on i1. |
| Static rank-two f64 tensors | At most 16 elements per value. Pack row-major cells in a fixed vector. Matmul uses separate multiplies and adds in ascending contraction index from positive zero. No FMA or reassociation. |
| Calls and returns | One internal func per retained MIR function. Stable numeric symbols and block names. |
| Forward Jump/Branch | cf branches; no values are carried across edges, and cross-block local reads are rejected before emission. Back edges are rejected. |
| Two-arm match on i64 payloads | Two-lane i64 representation holds arm and payload. scf.if executes exactly the selected handler. |
| Output and traps | Private host functions handle buffered formatting and the first language error. Error calls carry the original half-open source byte span. Commit output only after entry returns. |

The backend checks a conservative expanded budget of 512 MIR instructions, counting both arms and each static call occurrence. It rejects recursion, depth beyond the VM evaluation limit and backward CFG edges. These limits bound work, output, temporaries and matrix copies below the default VM budgets. They preserve successful execution inside the admitted subset while permitting earlier rejection at backend selection. Unsupported types, operators and builtins produce E_MLIR at the originating source span. All emitted operations derived from MIR carry a source location; the entry wrapper and runtime declarations are synthetic. See DIALECT_AND_PASS_POLICY.md for tool-level verification.
