# C06 Semantic Amendment — Bounded Standard Library Contract

## 1. Status

C06-R1 qualifies the current compiler-owned standard-library surface. It does not broaden the source language into a generic portable standard library.

The standard modules are embedded by `crates/mn-core/src/frontend/project.rs`. They are not packages and do not imply a package registry, filesystem capability or external dependency resolver.

## 2. Supported modules

| Module | Supported contract |
|---|---|
| `std::core` | `identity<T>(value)` for admitted scalar types and `assert(bool)`, which returns unit or reports `E_ASSERT`. |
| `std::math` | `square(i64)` uses checked integer multiplication; `square(f64)` uses the language's binary64 arithmetic. |
| `std::collections` | Integer-only arrays/vectors, persistent integer maps/sets, bounded `range`, `sum`, lookup and membership operations. Updates do not mutate the source value. Collection and fuel limits remain active. |
| `std::string` | `chars` counts Unicode scalar values; `bytes` counts UTF-8 bytes. Both operate on valid language strings. |
| `std::error` | Integer `Option` and `Result` constructors, predicates, fallback/recovery, error-code extraction and `checked_div`. Division by zero returns error code `1`; signed division overflow returns error code `2`. |
| `std::tensor` | Positive static rank-2 CPU `f64` tensors. Constructors are fixed 2×2; transpose, sum, rows and columns preserve checked shape/allocation rules. |
| `std::nn` | Pure fixed-shape CPU `f64` functions `dense`, `square`, `squared_error` and the seven-parameter `mlp` documented in `NEURAL_NETWORK_API.md`. |

All operations retain exact argument typing. There is no implicit numeric conversion or generic element promotion.

## 3. Bilingual behavior

English and Mongolian keyword/import aliases enter the same canonical frontend path. C06 verifies a Mongolian `std::collections` and `std::math` program against its English semantics. This does not claim that every future library name has a Mongolian alias.

## 4. Backend contract

For the accepted C06 fixture, observable output and error codes must agree across:

- reference interpreter;
- optimized MNVM;
- unoptimized MNVM;
- MNBC encode/decode execution.

The standard library does not claim native AOT, MLIR, CUDA, OpenVINO or cross-platform qualification.

## 5. Failure contract

Invalid calls fail during checking with `E_TYPE`, `E_ARGUMENTS` or `E_MODULE` as applicable. Runtime resource and arithmetic failures return `E_LIMIT`, `E_OVERFLOW` or `E_ASSERT` without publishing partial buffered output. The existing compiler resource budgets remain the controlling limits.

## 6. Deferred surface

`std::io`, `std::fs`, `std::path`, `std::time`, `std::random` and `std::convert` remain planned. Adding placeholder modules would misrepresent implementation status and is outside C06-R1.
