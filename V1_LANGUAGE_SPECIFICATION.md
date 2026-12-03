# Proposed v1 source contract for qualification

The following is the scope submitted for review. No stable edition has been ratified. For syntax use SPEC.md, grammar.ebnf, LANGUAGE_SPECIFICATION_UPDATE.md and the later productions in LANGUAGE_SPECIFICATION.md. An unresolved conflict among these references blocks the freeze.

| Surface | Proposed normative rule |
|---|---|
| Source and names | Accept UTF-8. Normalize XID identifiers to NFC for comparison and retain original byte spans in diagnostics. Apply the mixed-script and limited confusable policy of SPEC.md. Its bilingual keyword table defines canonical aliases. |
| Scalars | Immutable bindings, checked i64 arithmetic, binary64 floating point, bool and UTF-8 strings. Explicit conversions follow TYPE_SYSTEM_SPECIFICATION.md. Preserve failure and observable output ordering under optimization. |
| Functions and modules | Validate names, argument count and types, return type and visibility before execution. Resolve imports deterministically under MODULE_SYSTEM_SPECIFICATION.md. |
| Tensors | For rank-two f64 matmul unify inner extents, produce the two outer extents, and reject incompatible static shapes before evaluation. Allocation bounds apply to every backend. |
| Values and effects | Bindings and function-local values follow the reference execution rules. Raw device pointers, general user-defined borrowing, concurrency, distributed cancellation and async scheduling have no proposed stable source contract. |
| Errors | Preserve bilingual diagnostic code, source location and exit class for each conformance fixture. Human-readable wording may improve. |
| AD | Use AD_API_REFERENCE.md and AUTODIFF_SPECIFICATION.md for the experimental differentiation domain, seed types and failure cases. Promotion requires exact-candidate numerical evidence. |

English and Mongolian fixtures must have equivalent observable results on each supported backend. Compiler-private HIR and MIR layouts may evolve independently.
