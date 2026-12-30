# Optimizer contract · Phase 15

The CPU trainer owns seven binary64 parameters ordered as `[w0,b0,w1,b1,v0,v1,c]`. Every update receives the seven components of the gradient of the current mini-batch mean squared error, all evaluated at the same pre-update weights. Each batch starts with fresh gradients. A step updates every parameter, including the three biases.

## Initialization and state

Accept any unsigned 64-bit seed and a finite learning rate η with 0 < η ≤ 1. The initial update count is zero. Both seven-element moment arrays begin at +0.0. For each of six draws, start with the seed as the SplitMix64 counter, add 0x9e3779b97f4a7c15, mix with the standard xor-shifts 30, 27 and 31 and multipliers 0xbf58476d1ce4e5b9 and 0x94d049bb133111eb. All counter and mixing arithmetic wraps modulo 2⁶⁴. Convert the top 53 bits to binary64 and multiply by 2⁻⁵³, yielding u0 … u5 in [0,1).

| Parameter | Initial value |
|---|---|
| w0 | 0.25 + 0.5 u0 |
| b0 | 0.05 + 0.2 u1 |
| w1 | −(0.25 + 0.5 u2) |
| b1 | 0.05 + 0.2 u3 |
| v0 | 0.25 + 0.5 u4 |
| v1 | −(0.25 + 0.5 u5) |
| c | 0 |

Opposite first-layer slopes and nonzero biases break hidden-unit symmetry at initialization. Both output weights are nonzero so either hidden unit can receive a gradient. The seed and initialized weights are part of the checkpoint. Resumption uses the serialized weights and moments directly.

## Update rules

Let g be one gradient component and w the corresponding old weight. Let t be the count of successfully applied updates plus one. SGD computes w′ = w − ηg and retains zero moment arrays. Adam and AdamW use β1 = 0.9, β2 = 0.999, ε = 1e−8. Evaluate in binary64:

1. m′ = β1 m + (1 − β1) g.
2. v′ = β2 v + (1 − β2) (g × g).
3. m̂ = m′ / (1 − β1ᵗ), v̂ = v′ / (1 − β2ᵗ).
4. u = m̂ / (sqrt(v̂) + ε).
5. Adam computes w′ = w − ηu. AdamW computes w′ = w × (1 − η × 0.01) − ηu.

Bias correction uses integer powers. Decoupled decay applies to every weight and bias and does not enter the moments. Each intermediate used for the update must be finite. In particular, an overflowing squared gradient is an error. Finite subnormal results and underflow follow binary64 arithmetic.

Updates are transactional. A rejected step leaves weights, moments and step count intact. Reject nonfinite inputs, negative second moments, invalid learning rates and counts beyond 1,000,000. A state at the limit remains valid for evaluation and serialization. Loading requires zero moments for SGD and for any optimizer at step zero. Numeric zero includes either sign. The optimizer state is bounded by the seven-parameter model shape. CPU comparisons on other toolchains should use specified numerical tolerances. Restart equivalence is tested on the same executable.
