# Phase 14 derivative rules

The transform consumes a typed, topologically ordered graph. It saves every primal in source evaluation order and emits ordinary typed Mongolia expressions. A forward pass runs after the primal pass for JVP. A reverse pass walks node IDs in descending order for VJP or grad. Within one node it contributes to the left operand before the right operand. Repeated input IDs accumulate each contribution in that order. Grad seeds a scalar result with 1.0. A VJP seed has the exact result type, and a JVP seed has the exact parameter type. The output of a JVP has the primal result type. The output of a VJP or grad has the parameter type.

| Primal | JVP for directions u, v | VJP for cotangent g |
| --- | --- | --- |
| Input x | supplied direction | accumulated adjoint |
| Constant | structural zero | no contribution |
| Unary minus x | −u | −g |
| x + y | u + v | g, g |
| x − y | u − v | g, −g |
| x * y | u * y + x * v | g * y, g * x |
| q = x / y | (u − q * v) / y | g / y, −((g * q) / y) |
| X @ Y | U @ Y + X @ V | G @ transpose(Y), transpose(X) @ G |
| transpose(X) | transpose(U) | transpose(G) |
| sum(X) | sum(U) | fill the input shape with g |
| Matrix literal | construct a matrix of cell tangents in row-major order | select each cell of G in row-major order |

Scalar and elementwise formulas use f64 with the existing floating-point semantics. Elementwise operations require identical shapes. Structurally absent tangents and adjoints are skipped. An unconnected output produces positive zero of its exact type; a supplied numerical zero is an ordinary IEEE operand. Singularities, overflow, infinity and NaN can therefore produce nonfinite derivative values. Smooth finite neighborhoods are the domain of numerical gradient checks. Matrix transpose and sum follow the existing rank-two semantics. Tensor literals preserve duplicate references. Existing positive-dimension shape rules apply throughout.

The compiler uses internal fill and row-major cell extraction for the pullbacks. Tensor sign changes multiply by −1 elementwise. Each generated binding is immutable; adjoint accumulation introduces a fresh binding for each addition. Rule emission is linear in graph edges and nodes, irrespective of fan-out. Ordinary tensor reads and result materialization incur the runtime's existing copy and work charges.

Before accepting a derivative, the compiler bounds generated syntax at 65,536 nodes (including statements), and aggregate retained parameter and temporary payload at 1,000,000 f64-equivalent cells. Whole-program compilation allows at most 250,000 generated syntax nodes and 4,000,000 retained cells across derivative bodies. These are compile-time expansion and payload estimates. Evaluator scratch allocations, AST overhead, and nested caller state are additional. The ordinary backend limits also apply.
