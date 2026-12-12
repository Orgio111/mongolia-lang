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
|17, 18|Eq, Lt|Compare supported same-type scalar values, produce bool. `Eq` accepts i64, f64, bool, and string; `Lt` remains limited to supported ordered values.|
|19, 20|Not, And|Consume one or two Boolean values.|
|21|Jump target|Empty stack edge, same-function block ID.|
|22|Branch yes no|Consume sole bool and select target block.|
|23, 24|Return, UnitReturn|Return a value or unit, terminating at entry return.|
|25|EnterConst depth index|Fused expression-entry check and literal push at the same span.|

Comparison and control-flow instructions are available to bytecode producers. The legacy instructions remain compatible; C02 adds the bounded source control-flow subset documented below.

## MNBC 2
26 Builtin(id, arity) consumes arity operands checked against the standard operation table. 27 legacy `Data(operation, layout)` consumes one checked scalar or nominal value. 28 Case(left, right, depth) calls the handler selected by the enum discriminant. 29 TryBind propagates absence/error to the caller or appends an i64 local. 30 Each(callback) visits a verified unary unit-returning function. All five require format 2. Array and collection limits apply during verification and execution.

## MNBC 3 derivative primitives

| Opcode | Builtin ID | Stack inputs | Result | Execution |
|---|---|---|---|---|
| 26 | 30, AdFill | Tensor[M,N], f64 | Tensor[M,N] | Allocates a checked fresh buffer and replicates the scalar across its cells. |
| 26 | 31, AdCell | Tensor[M,N], i64 | f64 | Reads a row-major cell at a zero-based index. Negative or out-of-range indices trap with E_AD_INDEX. |

Both operations encode arity 2. Their numeric IDs are available to verified bytecode and compiler-generated functions. They have no source-level standard-library names.

## MNBC 4 bounded C02 control flow

| Opcode | Name and immediates | Effect |
|---|---|---|
|31|ForEnter binder, body, exit|Consume an integer sequence, bind its first item in the absolute local slot, and branch to body or exit. Opens one nested iteration state.|
|32|ForNext binder, body, exit|Advance the nearest active iteration, bind the next item, and branch to body or exit. Consumes no stack value.|
|33|ClearIter|Clear the nearest active iteration for `break`.|
|34, 35|BindAt slot, TryBindAt slot|Store a checked value in an absolute local slot. `TryBindAt` propagates an empty/error value before storing.|
|36|Unreachable|Terminal instruction for a verifier-sealed non-unit fallthrough block; reaching it traps.|

Version 4 requires branch targets and local slots to pass bytecode verification. Nested loops use a stack of iteration states. `continue` reaches `ForNext`; `break` clears the nearest state before jumping to the loop exit.

## MNBC 6 bounded immutable move

| ID | Name and immediates | Effect |
|---|---|---|
|37|`Take(slot)`|Consume a local or parameter `string`/rank-2 tensor value without the ordinary read-copy, mark the slot moved, and push the value. Later `Local(slot)` or `Take(slot)` operations trap with `E_MOVE`.|

Opcode 37 requires MNBC version 6. The verifier rejects unsupported types, invalid slots, and any path that reads or moves a slot after `Take`. Move is deliberately unavailable in MLIR and AD lowering, and does not establish general ownership or borrowing semantics.

## MNBC 5 bounded C03 nominal records

| ID | Name and immediates | Effect |
|---|---|---|
|27|`Data(operation, layout, arity)`|The v5 form adds an explicit arity word. `Record` consumes one scalar per record field and constructs an immutable nominal value; `Field(index)` consumes one nominal value and extracts the checked scalar field. Legacy `First`, `Second`, `Payload`, and `Tag` operations retain their C02 meanings.|

The v5 encoder selects format 5 for multi-field nominal types in function signatures, multi-field layouts, `Field(index)` operations, or non-unit data arity. The verifier checks operation identity, decoded layout, field index, arity, and stack types before execution. MNBC 1–4 remain decodable for legacy single-field records and binary enums; a v5-required operation or type under a lower header is rejected.
