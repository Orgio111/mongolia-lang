# Phase 14 differentiation contract · 0.3.0-dev.1

The source operators grad, jvp and vjp accept a resolved unary numerical function. Its input and output must each be f64 or a statically shaped, nonempty rank-two f64 tensor. grad requires scalar output. For f : X → Y at x, jvp(f)(x,d) returns J(x)d in Y for d in X. vjp(f)(x,s) returns J(x)ᵀs in X for s in Y. grad(f)(x) is vjp with scalar seed 1. Tensor pairing is the row-major elementwise inner product. The primal remains available as an ordinary function call.

## Decision AD-001

Use a bounded, typed graph extracted from the checked primal and compile its derivative into a flat ordinary function. Static topology allows both the AST interpreter and MNVM to execute the same transform with their normal type, shape, fuel and bytecode checks. Dynamic tapes would add a second runtime execution protocol. Keep reverse mode for scalar gradients and pullbacks and forward mode for directional derivatives. Preserve source coordinates and operation order for surviving primal calculations. A derivative has its own work and allocation cost.

## Admitted programs

The operator applies after name resolution and specialization. Immutable bindings, real constants, parameter reads, supported arithmetic and first-order acyclic calls form a finite graph. Tensor literals can depend on differentiable scalar expressions. Distinct edges from a repeated operand each contribute to its adjoint. The compile-time rule whitelist applies to the entire target body, including discarded and unused computations. Print, recursion, discrete conversions, branching, iteration, propagation, higher-order differentiation and foreign effects require separate rules. Static shape equality is exact. Rank-zero and empty tensor types, implicit broadcasting, mutation and tensor views are outside this phase.

## Numerical domain

Use the existing binary64 primitive operations. The derivative rules concern smooth inputs with defined finite primal intermediates. At an IEEE singularity, overflow or underflow, the actual ordered operations determine signed zero, infinities and NaNs. There is no subgradient convention for unregistered primitives. Algebraic identities are tested at regular finite inputs. A structurally disconnected input receives a zero of its own shape. Refer to GRADIENT_RULE_REGISTRY.md for the exact admitted operations.

## Acceptance

Run scalar closed-form and finite-difference oracles, tensor entry and directional checks, the JVP–VJP inner-product identity, and bilingual source, runtime and bytecode parity. Check source spans, invalid shapes/seeds, recursion, effects, unsupported types and bounded compiler work. Retain Phase 13 as the control for unchanged programs.
