# Automatic differentiation calls

Phase 14 targets first derivatives of a named function with one input. For a function from type X to type Y, both types must be f64 or a positive, static rank-two f64 tensor. Tensor tangent and cotangent values have exactly the shape of the corresponding primal. The mode and target name are resolved at compile time. The call returns the derivative value.

| English | Mongolian | Arguments | Result |
| --- | --- | --- | --- |
| `grad(f)(x)` | `уламжлал(f)(x)` | x of type X, Y must be f64 | gradient of type X, equivalent to a VJP with seed 1.0 |
| `jvp(f)(x, v)` | `шүргэгч(f)(x, v)` | x and direction v of type X | directional derivative of type Y |
| `vjp(f)(x, w)` | `хосшүргэгч(f)(x, w)` | x of type X and cotangent w of type Y | Jacobian transpose applied to w, of type X |

The program may mix English and Mongolian spellings. The two new Mongolian names are provisional. JVP and VJP spellings become operators in the two-parenthesis form. Existing single-parenthesis calls to functions with those names retain ordinary function resolution. The gradient keyword already belonged to the reserved vocabulary in Phase 13.

The target must be a named function. Ordinary module visibility and generic specialization apply. Imported functions can be named through an import alias. Generic targets can be inferred from x or explicitly specialized with the complete ordered scalar type-argument list when the target has multiple parameters. The AD eligibility check applies to the selected, resolved function body and its called functions. See DIFFERENTIABLE_IR.md and GRADIENT_RULE_REGISTRY.md for the operation set and resource limits. A derivative operator by itself does not create a first-class function value.

```mn
fn square(x: f64) -> f64 { return x * x; }
fn main() {
    print(grad(square)(3.0));
    print(шүргэгч(square)(3.0, 2.0));
    print(vjp(square)(3.0, 0.5));
}
```

Expected lines are `6.0`, `12.0`, and `3.0`.
