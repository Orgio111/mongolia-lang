# C04 Semantic Amendment — Independent Scalar Generic Function Parameters

## 1. Accepted language subset

A function may declare one or two independent scalar type parameters. Each parameter is specialized independently over the closed domain:

```text
fn choose<A,B>(first:A, second:B)->A {
    return first;
}
```

The equivalent Mongolian spellings use the same semantic parameter positions. Generic records remain under the C03 one-parameter same-scalar rule; C04 does not change nominal layout.

## 2. Specialization

For `n` function parameters where `n ∈ {1,2}`, the frontend eagerly constructs the Cartesian product of the four admitted scalar types:

```text
{i64, f64, bool, string}^n
```

The maximum is therefore 4 specializations for one parameter and 16 for two parameters. Each specialization reparses the function signature and body with a concrete substitution map before linking. There is no runtime type erasure or vtable dispatch.

A specialization stores its complete selected vector, in declaration order. Matching is exact; numeric coercion is not introduced.

## 3. Inference and explicit selection

An inferred call selects a unique specialization whose ordered parameter types equal the ordered argument types:

```text
choose(21, "x")
```

An explicit call supplies the same number of scalar type arguments in declaration order:

```text
choose<i64,string>(21, "x")
```

An explicit selection is only a selector. Runtime argument types still have to match the selected specialization exactly. Missing, extra, or non-scalar selections that do not resolve to a specialization produce a controlled argument diagnostic.

## 4. Bounds

The existing local unary trait-bound subset remains supported for generic functions. A bound is checked against the selected scalar slot. Associated types, blanket implementations, trait objects, defaults, operator traits, and dynamic dispatch remain outside the accepted C04 contract.

## 5. Rejected forms

- Three or more function type parameters: `E_LIMIT`.
- Duplicate parameter names: `E_DUPLICATE`.
- Generic records with independent parameters: not part of C04.
- Generic collections, tensor dtypes, const parameters, and shape parameters: deferred.
- Implicit numeric conversion: rejected by exact signature matching.

## 6. Backend contract

The reference runtime and MNVM execute the same linked concrete function body. MNBC retains the existing version selection rules; C04 does not add a new value representation or wire opcode. Native/MLIR qualification is unchanged and is not expanded by this amendment.
