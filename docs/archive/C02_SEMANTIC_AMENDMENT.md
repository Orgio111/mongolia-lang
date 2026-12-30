# C02 Semantic Amendment

**Status: Accepted for bounded C02 subset**
**Verification baseline:** C01 local bounded compiler baseline; C02 implementation verified on branch `security-remediation-20261209` at committed HEAD `6d900212632096c6d5134ef5f5fce5fd30c4d76e`
**Scope:** Conditional and bounded sequence control flow for the immutable v0.1 scalar/rank-2 subset.

## Supported syntax

English and canonical Mongolian aliases are equivalent:

| English | Mongolian |
|---|---|
| `if` | `хэрэв` |
| `else` | `үгүйбол` |
| `for` | `бүр` |
| `in` | `дотор` |
| `break` | `зогсох` |
| `continue` | `үргэлжлэх` |

Supported forms:

```text
if condition { statements } else { statements }
for item in integer_sequence { statements }
break;
continue;
a == b
```

`for` iterates an evaluated `Array<i64>` or integer vector once, from index zero to the final element. Existing callback-shaped `for` syntax remains supported and retains its existing callback semantics. The accepted ordinary loop body is still bounded by parser, checker, fuel, depth, output, and allocation limits.

`while`, `loop`, assignment, closures, ownership, and value-producing conditional expressions remain deferred. Reserved words alone do not imply those features are executable.

## Evaluation and scope

1. Conditions and sequence expressions evaluate left to right before their selected body or first iteration.
2. An `if` evaluates exactly one branch. An absent `else` is an empty branch.
3. Each branch and loop body creates a lexical scope. Immutable bindings do not escape that scope. Nested scopes may reuse names; duplicate names in one scope remain errors.
4. A loop binder is an immutable `i64` binding visible only in its body. It is rebound for each iteration.
5. `break` exits the nearest loop. `continue` starts the next iteration of the nearest loop.
6. `return` exits the enclosing function from any nested control-flow scope.
7. Existing `let ... ?` propagation still exits the enclosing function on an empty/error value.
8. Expressions retain existing left-to-right evaluation order and exact-type rules.
9. Equality `==` accepts two values of the same scalar type among `i64`, `f64`, `bool`, and `string`, and returns `bool`. Tensor, collection, nominal, unit, and mixed-type equality are rejected. Floating equality follows Rust `f64` behavior, including `NaN != NaN` and `-0.0 == 0.0`.

## Static control-flow rules

- `if` conditions must be `bool`.
- `for` sources must be `Array<i64>` or integer vectors.
- `break` and `continue` require an enclosing `for`.
- Statements after a path that cannot fall through are `E_UNREACHABLE`.
- A non-unit function must return a value on every path that can fall through the function body. A `for` may execute zero times, so it never proves a function return by itself.
- Return expressions must exactly match the declared result type.
- Control-flow is checked in functions that are not reachable from `main` too.

## Budgets and diagnostics

Existing source, expression, runtime depth, fuel, output, allocation, and bytecode limits remain active. Every condition, sequence, body statement, iteration transition, and recursive call consumes existing execution budget. Resource exhaustion returns `E_LIMIT`; malformed input and invalid control flow return `Result` diagnostics with original UTF-8 spans and never rely on user-input panics.

## Backend status

- Reference interpreter: implemented and verified for the supported C02 slice.
- MNVM/MNBC: implemented and verified for the same slice, with version 4 scoped-control encoding while MNBC 1-3 remain decodable.
- AD: control-flow inside differentiated targets remains rejected with `E_AD`.
- MLIR/native: new backward-edge and scoped-local control flow remains rejected as unsupported; no native qualification claim is made.
- OpenVINO, GPU/NPU, package, ownership, async, and cross-platform release gates are unaffected.
