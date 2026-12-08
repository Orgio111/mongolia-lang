# Neural network API · Phase 15

Import `std::nn` in a Mongolia project. This source module uses the same checked binary64 arithmetic on the interpreter and MNVM. Every operation is pure. Its functions also work inside Phase 14 differentiation targets.

| Function | Calculation |
| --- | --- |
| `dense(x, w, b) -> f64` | Scalar affine layer, w × x + b. All arguments are f64. |
| `square(x) -> f64` | Smooth activation x², including derivative zero at x = 0. |
| `squared_error(prediction, target) -> f64` | Square of prediction minus target. |
| `mlp(parameters, x) -> f64` | Two square-activated affine hidden units, followed by a two-input affine output. |

The model accepts a `Tensor<f64,[7,1]>` in the row order w0, b0, w1, b1, v0, v1, c. For hidden activations h0 and h1, the prediction is (v0 × h0 + v1 × h1) + c. This fixed positive shape is part of the API and checkpoint contract. One-hot row projections read each parameter using ordinary checked matrix products. The architecture and parameters are Mongolia library code. The compiler needs no model opcode.

The host training utility specializes a small top-level Mongolia function per batch of 1–8 ordered (x, target) pairs. It embeds only finite binary64 inputs as numeric literals. The function sums squared errors left to right from zero and divides by the actual batch length. Training calls native `grad` on that scalar loss with the entire parameter column as its single differentiable argument. Each call starts with fresh adjoints. Evaluation computes just the loss. Both modes use the same forward computation. There is no dropout, mutable layer state, implicit dtype promotion or broadcasting. A batch fails on a nonfinite loss or requested gradient before optimizer state can change.

The binding parses and checks the generated program each batch. MNVM also lowers the program to MIR and verified bytecode before execution. This favors reuse of the verified language entry points at the cost of compilation per step. Output crosses the binding as the language's round-trippable printed f64 values. The model has seven trainable scalars and gives a quadratic prediction as a function of its input. Wider layers, arbitrary architectures and lower-precision execution remain future work.
