# Two-layer CPU training example

The synthetic regression fixture has eight ordered rows. Inputs are −1, −3/4, −1/2, −1/4, 1/4, 1/2, 3/4 and 1. Each label is exactly 1/2 + x/8 + 3x²/8. The fixture uses dyadic fractions, so parsing a row introduces no rounding error in binary64. Use benchmarks/data/phase15.csv to reproduce it.

The two hidden units compute hᵢ = (wᵢx + bᵢ)². The output is v₀h₀ + v₁h₁ + c. All seven weights and biases participate in differentiation and updates. The objective reported by the driver is mean squared error over the entire supplied dataset. Training uses the gradient of the current mini-batch.

From the repository root, build the training executable and choose fresh output paths.

```sh
cargo build --workspace --release --locked
target/release/mn-train train benchmarks/data/phase15.csv initial.mnt --steps 0 --batch 4 --seed 15003 --optimizer adam --rate 0.02 --backend interpreter
target/release/mn-train resume initial.mnt halfway.mnt --steps 12 --backend interpreter
target/release/mn-train resume halfway.mnt trained.mnt --steps 12 --backend vm
target/release/mn-train eval trained.mnt benchmarks/data/phase15.csv --backend vm
target/release/mn-train inspect trained.mnt
```

Training, evaluation and continuation are exercised by `python3 scripts/phase15_training.py target/release/mn-train`. It uses Python binary64 arithmetic and the model equations directly. For each optimizer and backend, the oracle compares all seven weights after every one of six mini-batch updates. The reported whole-dataset loss is checked alongside the parameters. An independent centered finite difference of the first batch objective checks each component of its analytic gradient.

Checkpoint comparisons include weights, optimizer moments, step and embedded dataset bytes. A single 24-step run must agree byte for byte with a 12-step run resumed on the other backend for 12 steps; the final full-dataset loss must be below the initial loss. The checks also require successful read-only evaluation and rejection of malformed CSV and malformed checkpoints. The fixture measures fitting and replay correctness; it provides no estimate of generalization accuracy.

## Local Linux result

The release executable returned exit 0 for the acceptance runner. The initial full-dataset MSE was 0.579450013591. After six steps at learning rate 0.02 it was 0.267812148714 with SGD, 0.228693823982 with Adam, and 0.228932942739 with AdamW. At 24 Adam steps it reached 0.0296568900058. Both backends produced identical checkpoint bytes on this host, including when a checkpoint was restored on the other backend.

The maximum weight deviation from the independent update calculation across all 252 comparisons was 3.34 × 10⁻¹⁶ or less. The centered-difference step is 10⁻⁵ × max(1, |pᵢ|). The maximum analytic versus numerical gradient difference was 1.23 × 10⁻¹⁰ or less. The harness uses relative and absolute tolerances of 2 × 10⁻¹⁰ for updates and losses and 2 × 10⁻⁷ for finite differences. The hold-out test reads a separate CSV and checks MSE against independent predictions at those inputs. See verification/phase15/training-acceptance.log for the observed values.
