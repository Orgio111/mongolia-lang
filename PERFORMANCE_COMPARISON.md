# Phase 14 CPU performance

Linux release builds on AMD EPYC 9V74 80-Core Processor, Rust 1.100.0. The harness alternated parent and candidate fixtures over 30 shuffled rounds on CPU 0, seed 14003. Each in-process sample warms up ten times. Shared host load was uncontrolled. Raw observations, bootstrap median intervals, variance, both executable hashes, input programs, RSS samples and independent reference values are in verification/phase14/benchmark.json.

| Fixture | Phase | Compile µs | Interpreter µs | VM µs | HIR ops | Image bytes | Exec peak RSS KiB¹ |
|---|---|---:|---:|---:|---:|---:|---:|
| scalar1/primal | 13 | 7.18 | 0.42 | 0.48 | 10 | 360 | 1632 |
| scalar1/primal | 14 | 7.38 | 0.41 | 0.46 | 10 | 360 | 1736 |
| scalar1/grad | 14 | 22.02 | 1.24 | 0.91 | 35 | 1176 | 1728 |
| scalar1/jvp | 14 | 20.82 | 1.19 | 0.87 | 34 | 1115 | 1776 |
| scalar4/primal | 13 | 16.15 | 0.98 | 0.90 | 31 | 870 | 1604 |
| scalar4/primal | 14 | 16.20 | 0.98 | 0.88 | 31 | 870 | 1732 |
| scalar4/grad | 14 | 66.29 | 4.56 | 2.78 | 125 | 3828 | 1772 |
| scalar4/jvp | 14 | 61.31 | 4.40 | 2.55 | 121 | 3635 | 1700 |
| scalar16/primal | 13 | 49.37 | 3.39 | 2.68 | 115 | 2910 | 1632 |
| scalar16/primal | 14 | 52.08 | 3.28 | 2.58 | 115 | 2910 | 1696 |
| scalar16/grad | 14 | 264.91 | 18.37 | 9.79 | 485 | 14436 | 1728 |
| scalar16/jvp | 14 | 245.70 | 16.87 | 9.35 | 469 | 13715 | 1732 |
| tensor2x3/primal | 13 | 29.44 | 0.60 | 0.64 | 28 | 868 | 1612 |
| tensor2x3/primal | 14 | 28.67 | 0.60 | 0.63 | 28 | 868 | 1752 |
| tensor2x3/grad | 14 | 42.27 | 2.63 | 2.14 | 52 | 1683 | 1752 |
| tensor2x3/jvp | 14 | 44.50 | 1.81 | 1.47 | 54 | 1651 | 1784 |

¹ Median of nine independent CLI peak-RSS measurements per workload. This includes loading the executable and the bytecode image. Compile covers source parsing through bytecode encoding. VM execution reuses the compiled image. Graph growth is measured as emitted typed HIR operations.

On the unchanged 16-stage scalar fixture, compile median time changed by +5.5%.
On the unchanged 16-stage scalar fixture, vm median time changed by -3.9%.

The generated derivative retains primal values and materializes intermediate adjoints. Extra instructions and local tensor copies contribute to the measured CPU and image-size costs. The small fixtures characterize this implementation only.

To reproduce, build the parent af21acb and candidate in distinct release target directories using the locked workspace. From the Phase 14 repository run `python scripts/phase14_benchmark.py PATH_TO_PARENT_TARGET target`. Both directories need release/mn and release/libmn_core.rlib. The reproducible fixtures include scalar chains of 1, 4 and 16 stages and a rectangular matrix contraction.
