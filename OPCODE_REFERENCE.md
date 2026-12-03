# MNBC 1 opcode reference

| ID | Name and immediates | Effect |
|---|---|---|
|0|Statement|Charge one statement.|
|1|Enter depth|Check expression nesting and charge expression fuel.|
|2, 3|Const index, Local slot|Push a constant or initialized binding. Local tensor/string copies spend work.|
|4, 5, 6|Bind, Drop, Print|Consume top value and bind, discard, or buffer one output line.|
|7, 8, 9|Neg, I64, F64|Checked negation or explicit numeric conversion.|
|10–14|Add, Sub, Mul, Div, Matmul|Consume two operands. Verify type, shape and scalar numeric rules.|
|15|Tensor rows cols|Pop rectangle cells, build row-major f64 tensor.|
|16|Call function depth|Move typed arguments to new frame. Return one result.|
|17, 18|Eq, Lt|Compare two same-type numbers, produce bool.|
|19, 20|Not, And|Consume one or two Boolean values.|
|21|Jump target|Empty stack edge, same-function block ID.|
|22|Branch yes no|Consume sole bool and select target block.|
|23, 24|Return, UnitReturn|Return a value or unit, terminating at entry return.|
|25|EnterConst depth index|Fused expression-entry check and literal push at the same span.|

Comparison and control-flow instructions are available to bytecode producers. The Phase 11 source grammar is unchanged.

## MNBC 2
26 Builtin(id, arity) consumes arity operands checked against the standard operation table. 27 Data(operation, layout) consumes one checked scalar or nominal value. 28 Case(left, right, depth) calls the handler selected by the enum discriminant. 29 TryBind propagates absence/error to the caller or appends an i64 local. 30 Each(callback) visits a verified unary unit-returning function. All five require format 2. Array and collection limits apply during verification and execution.

## MNBC 3 derivative primitives

| Opcode | Builtin ID | Stack inputs | Result | Execution |
|---|---|---|---|---|
| 26 | 30, AdFill | Tensor[M,N], f64 | Tensor[M,N] | Allocates a checked fresh buffer and replicates the scalar across its cells. |
| 26 | 31, AdCell | Tensor[M,N], i64 | f64 | Reads a row-major cell at a zero-based index. Negative or out-of-range indices trap with E_AD_INDEX. |

Both operations encode arity 2. Their numeric IDs are available to verified bytecode and compiler-generated functions. They have no source-level standard-library names.
