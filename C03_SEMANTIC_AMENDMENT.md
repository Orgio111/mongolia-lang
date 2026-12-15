# C03 Semantic Amendment - Multi-field records

**Status:** Accepted for bounded development subset
**Phase:** C03
**Language version:** 0.4.0-dev.3 development line

## Record syntax

A record has one generic scalar parameter and one to sixteen named fields. Every field uses that same scalar parameter:

```text
struct Point<T>{x:T,y:T}
let p:Point<i64> = Point::new(3,4)
print(p.x)
```

Mongolian aliases are equivalent:

```text
бүтэц Цэг<Т>{нэг:Т,хоёр:Т}
хувьсагч цэг:Цэг<бүхэл64>=Цэг::new(3,4)
хэвлэх(цэг.нэг)
```

The parser accepts an optional trailing comma. Empty records, duplicate fields, `new` as a field name, and more than 16 fields are rejected.

## Typing rules

For declaration layout `D<T>` with `n` fields:

- `D::new(e1,...,en)` requires exactly `n` arguments.
- Each argument must have the selected scalar type.
- `p.field` requires `p: D<T>` and a declared field name.
- The result of `D::new` and the receiver of field access retain declaration identity, scalar identity, sum/record kind, and field count.
- Different declarations remain incompatible even when field names and types match.
- Enum constructors and `tag`/`payload` retain the C02 single-payload contract.

No implicit conversion, ownership transfer, mutation, recursive storage, or mixed field type is introduced.

## Evaluation

Constructor arguments evaluate left to right. Field access copies the selected immutable scalar value according to existing runtime copy rules. Record construction stores all fields in declaration order.

Reference runtime and MNVM must produce identical output and diagnostics for the accepted subset.

## Resource and safety rules

The field count is bounded by `MAX_NOMINAL_FIELDS = 16`. Layout words use checked bounded packing. VM verifier checks data operation arity before stack access. Runtime rejects missing or out-of-range fields with `Result` errors.

## Bytecode

MNBC 1-4 retain their existing data operation encoding and decoding behavior for legacy single-field records and enums. MNBC v5 adds one arity word to opcode 27 (`Data(operation, layout, arity)`). Multi-field layouts and field operations require version 5. A v1-v4 header with a multi-field operation is rejected.

## Backend boundary

Reference runtime, MNVM and MNBC are verified for C03. MLIR/native lowering remains limited to the prior legacy nominal subset and returns an explicit unsupported diagnostic for multi-field operations. No physical GPU, NPU, OpenVINO, or cross-platform qualification is implied.
