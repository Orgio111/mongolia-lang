# Phase 15 CPU training measurements

With eight dataset rows, a batch of four and 24 Adam updates, each CPU backend reached a full-dataset MSE of 0.029656890005800757. The seven final binary64 weights agreed across backends, and independently evaluating both exported models using the scalar equations in Python reproduced the reported loss. This measures fitting the synthetic data.

| Measurement | Interpreter | MNVM |
| --- | ---: | ---: |
| Per training step, median µs (95% bootstrap interval) | 506 (486–744) | 752 (716–1079) |
| Full 24-step training command, median ms | 15.49 | 23.40 |
| End-to-end updates/s, from median command time | 1,549 | 1,026 |
| Peak RSS during training, median KiB | 2,492 | 3,104 |

The step timer includes selecting the batch, formatting and parsing the specialization, type checking, differentiation, execution, gradient decoding and updating all parameters. The VM additionally lowers and verifies bytecode. The full command includes process startup, reading the dataset, the 24 updates, final evaluation and publishing the checkpoint. The isolated warm CSV load averaged 2.39 µs per read/parse of this eight-row file at the median trial, with a 95% bootstrap interval of 2.35–4.12 µs. Larger datasets, a cold filesystem cache or another checkpoint filesystem can change these costs.

## Phase 14 control

Phase 14 has no training executable. As a compiler compatibility control, both releases ran the identical Phase 14 energy program (primal, grad, JVP and VJP) with the same expected output. The figures include new process startup. They primarily characterize small CLI invocations. The intervals overlap for each parent/candidate pair.

| Source execution | Phase 14 median ms (95% interval) | Phase 15 median ms (95% interval) |
| --- | ---: | ---: |
| Interpreter | 2.36 (2.22–2.50) | 2.33 (2.21–2.61) |
| VM | 2.56 (2.27–2.77) | 2.51 (2.31–2.86) |

## Reproduction

Use an x86-64 Linux host with a C compiler and Rust 1.100.0. Build both workspaces with `cargo build --release --workspace --locked` in separate target directories. The Phase 14 parent is 502a6627f6239d2cbe16bcba539648435a355592. From the Phase 15 root run:

```sh
python3 scripts/phase15_benchmark.py ../p14/target target
```

The captured host was Linux 6.18.57 with glibc 2.41 and an AMD EPYC 9V74 80-Core Processor. The runner pins itself and children to one allowed CPU (CPU 0 in this run). Frequency, competing host load and filesystem caches are uncontrolled. Release-profile CLI binaries use the locked workspace. The in-process probe compiles with rustc -O against the same library and the trainer’s loader, model and optimizer source.

The runner uses a fixed shuffled order, one warm-up round and nine measured rounds. Each step sample is the median of updates 5–24 in one independently initialized 24-step run. Each loader trial averages 256 actual warm Dataset::load calls. RSS uses a small C parent and Linux wait4 to isolate each child's peak. Percentile intervals resample nine round-level observations 2,000 times with seed 15003; small sample size limits precision. The fixture uses seed 15003, binary64 values, Adam learning rate 0.02, and the checked-in eight-row CSV. Raw samples, exact binaries and dataset hashes, versions, final weights and reference losses are in verification/phase15/benchmark.json. The pinned parent's native AD conformance reproduction is in verification/phase15/parent-gradients.log.
