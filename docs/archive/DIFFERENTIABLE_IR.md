# Phase 14 differentiable IR

The transform consumes the semantic checker’s resolved, typed primal HIR. After derivative bodies are materialized and type checked, the whole-module HIR verifier validates primal and derivative bodies together. Its IR is a finite ordered graph with one real input. Node IDs are zero-based vector indices. An operand ID is strictly less than its user's ID. Each node records an exact scalar or rank-two tensor type and the source byte span of the primal operation. The input occupies node zero. The result is an existing ID and can be the input itself.

The extractor interprets HIR operand stacks using IDs instead of runtime values. A read or immutable binding aliases an existing ID. A call evaluates its arguments in source order, then inlines the resolved body with fresh local slots and the evaluated IDs as parameters. This preserves shared uses within a call and evaluates separate calls separately. Graph traversal and result IDs depend only on program order. A call to a generated derivative or a recursive call is rejected before derivative emission. A source call must have real arguments and a real result. The public derivative target has exactly one argument. Unsupported effects, control flow, casts and discrete values produce compile errors even if their results are unused.

| Operation | Operands in order | Result |
| --- | --- | --- |
| Input or finite f64 constant | None | Declared input type or f64 |
| Negation | f64 | f64 |
| Addition, subtraction, multiplication, division | Two identical real types | Same type |
| Matrix product | [M,K], [K,N] | [M,N] |
| Transpose | [R,C] | [C,R] |
| Sum | [R,C] | f64 |
| Tensor literal | R × C scalar IDs in row-major order | [R,C] |

All tensor elements have type f64. Zero dimensions fail ordinary type checking. Operations have their HIR order even for discarded values. A pure discarded expression remains in the primal graph. In a reverse pass its output has no adjoint dependence on the function result. Forward-mode evaluation uses increasing IDs. Reverse-mode accumulation uses decreasing IDs and processes left operands before right operands for each binary rule.

The extractor limits one expansion to 4,096 nodes, 16,384 expanded visits, 32 active functions and 65,536 aggregate primal cells. Each call, statement and HIR operation charges a visit. Tensor nodes charge their exact checked element count, including input and output nodes. Scalar nodes charge one cell. Reads and aliases add no nodes and still consume visits. The cell bound describes numerical payload in the primal graph. Runtime copies, tangent and adjoint temporaries, generated code and process memory have distinct costs. Fuel and allocator checks continue to apply during execution.
