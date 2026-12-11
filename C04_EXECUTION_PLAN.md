# C04 Execution Plan — Two-Parameter Scalar Generic Functions

**Status:** Executed as a bounded development phase
**Branch:** `security-remediation-20261209`
**Verification HEAD:** `8fb30456542294745f40af203c5a13b196bf0a25`
**Release gate:** `HOLD`

## Scope

C04 extends the existing finite scalar function specialization model from one generic parameter to at most two independent generic parameters.

Included:

- Function declarations with one or two scalar parameters:
  - `fn choose<A,B>(first:A, second:B)->A { ... }`
  - Mongolian aliases are semantically equivalent.
- Closed scalar domain: `i64`, `f64`, `bool`, and `string`.
- Inferred selection from exact argument types.
- Explicit selection with comma-separated scalar arguments:
  - `choose<i64,string>(21, "x")`
- Deterministic eager specialization.
- At most 16 specializations per two-parameter function.
- Exact argument and result typing.
- Existing one-parameter unary local trait-bound compatibility.
- Reference runtime, MNVM, and MNBC round-trip parity for supported calls.

Deferred:

- Generic records with independent or mixed field parameters.
- Generic collections and tensor element parameters.
- Ownership, borrowing, lifetimes, and mutation.
- Associated types/constants, blanket implementations, defaults, operator traits, trait objects, and dynamic vtables.
- Const generics, shape generics, higher-kinded types, and open-ended inference.
- Native/MLIR lowering beyond the already qualified bounded subset.

## Implementation order

1. Replace the single generic selection metadata with a bounded vector of selected scalar types.
2. Parse up to two distinct parameters and optional existing local unary bounds.
3. Reparse each function body for the finite Cartesian scalar domain.
4. Parse comma-separated explicit scalar arguments.
5. Match explicit selections against the complete specialization vector.
6. Preserve existing one-parameter trait filtering and non-generic overload behavior.
7. Add bilingual, negative, and reference/MNVM/MNBC regression coverage.
8. Update specifications, completion matrix, registry, and acceptance evidence.

## Resource and diagnostic rules

- More than two generic parameters returns `E_LIMIT`.
- Duplicate parameter names return `E_DUPLICATE`.
- A malformed generic list returns `E_PARSE`.
- An explicit selection with no matching specialization returns `E_ARGUMENTS`.
- Specialization remains subject to existing module/project limits.
- Unsupported future generic forms must return a `Result` diagnostic rather than silently erase type information.

## Acceptance gates

- C04 integration tests pass for inferred and explicit two-parameter calls.
- All 16 scalar pairs are exercised with exact argument matching.
- English and Mongolian source forms agree.
- Existing unary trait-bound tests remain green.
- Reference runtime and optimized/unoptimized MNVM/MNBC results agree.
- Duplicate, over-limit, wrong-arity, wrong-type, and invalid-body cases return controlled diagnostics.
- Workspace build, test, format, and strict Clippy evidence remains green.
- Release remains `HOLD` because hosted CI, signing/provenance, hardware, and cross-platform runtime gates are open. Current local cargo-audit and external MLIR/OpenVINO bounded checks pass within their stated scopes.
