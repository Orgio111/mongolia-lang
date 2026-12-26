# C03 Execution Plan - Multi-field nominal records

**Status:** Executed as bounded development phase
**Branch:** `security-remediation-20261209`
**Verification HEAD:** `6d900212632096c6d5134ef5f5fce5fd30c4d76e`
**Release gate:** `HOLD`

## Scope

C03 extends existing scalar generic records from one field to up to 16 scalar fields.

Included:

- `struct Name<T>{first:T,second:T}` declarations.
- English and Mongolian source forms.
- Generated `Name::new(a,b,...)` constructor.
- Generated field accessors through `value.first` and `value.second`.
- Constructor arity and scalar type checking.
- Immutable reference-runtime representation containing all fields.
- MNVM execution and MNBC round-trip parity.
- Checked field-count and layout arithmetic.
- Legacy single-field records and binary enums.

Deferred:

- Ownership, borrowing, mutable fields, recursive records.
- Tuple fields, mixed field types, arbitrary enums and general pattern matching.
- Native/MLIR lowering of multi-field values; current MLIR lowering rejects these explicitly with a controlled diagnostic.
- Stable ABI claims for nominal layouts.

## Implementation order

1. Extend nominal layout metadata with checked field count.
2. Extend AST/HIR data operations to carry multiple operands.
3. Extend reference runtime and MNVM value representation.
4. Add MNBC v5 arity encoding while preserving MNBC 1-4 reads.
5. Add bilingual positive and negative regression tests.
6. Update specification and completion evidence.

## Acceptance gates

- `cargo check --locked -p mn-core` passes.
- C03 integration tests pass for reference, optimized MNVM, unoptimized MNVM, and encoded/decoded MNBC.
- Existing phase13 nominal behavior passes.
- Existing machine verifier and wire tests pass.
- Invalid records return diagnostics, not panics.
- MNBC v1-v4 legacy images remain decodable; multi-field images require v5.
- Native/MLIR scope is explicitly marked unqualified.
