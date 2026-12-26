# Reproducing the CPU suite

Use a clean copy of the Phase 17 commit and a Phase 18 checkout. Build each with Rust 1.100.0 and `cargo build --locked --release -p mn-cli --features mlir`. Set MN_MLIR_TOOLS to a directory containing MLIR and LLVM 19.1.7 binaries. Keep the Phase 17 ancestor available in Git. Use an LP64 OpenBLAS shared library exporting cblas_dgemm for the optional external comparison.

```sh
python3 benchmarks/phase18_kernel.py --isa-trials --blas "$OPENBLAS_LIB" --seed 18001
python3 benchmarks/phase18_kernel.py --isa-trials --blas "$OPENBLAS_LIB" --seed 18002
python3 benchmarks/phase18_programs.py "$PARENT_MN" target/release/mn "$MN_MLIR_TOOLS"
python3 scripts/phase17_native.py target/release/mn "$MN_MLIR_TOOLS" --all-levels
python3 scripts/phase18_kernel_check.py
```

The kernel harness builds the real bridge from the recorded Git ancestor and the current working source using the same GCC O2 flags, no fast math or contraction, and separate translation units. Each iteration changes an input and consumes an output. Compare seeds separately. Each square shape runs 1.5 million calls per observation, with two warm-ups and 15 randomly interleaved paired observations. The 95% percentile bootstrap uses 4,000 resamples of within-round ratios. The streaming test pre-touches three buffers of 64 MiB each, traverses disjoint 4×4 matrices once per timed interval, and checks the full output checksum afterward. Nine fresh processes per variant. It measures sustained traversal; cache-level or DRAM saturation is not established by this experiment.

OpenBLAS runs with one thread and resident inputs. Its timed call includes library dispatch; the harness allocates outside the timed loop. No transfer to another device occurs. Its timing uses finite exactly representable inputs. General BLAS does not guarantee the strict scalar reduction order. Greater sizes and multithreaded GEMM need separate experiments.

The program suite compares startup, scalar, repeated binary match/calls and matmul as full native builds and full process invocations. UTF-8 scalar counting, integer-vector reduction, and allocation/scanning of twenty 4096-element vectors execute through bytecode. Both versions compile and execute the same source. Every artifact is checked against MNVM. Record seven measured builds and 29 measured starts after two warm-ups, in randomized alternating version order. Artifact bytes, nanoseconds and Linux child peak RSS (KiB) are in programs.json. Startup RSS can include the launching process's pre-exec footprint. Small differences and apparent identical minima have limited resolution.

All timing scripts pin to the lowest allowed logical CPU. Tool versions, model, flags, raw samples and hashes are included. This virtualized Linux environment exposes neither stable clock-frequency controls nor reliable package temperature or power readings. Frequency, thermal state, co-tenancy and scheduling jitter remain uncontrolled. A release qualification run needs a dedicated host, governor, thermal and power telemetry. The old Phase 17 archive used another CPU; timings here use its compiler and source on the current machine.

Validate the two recorded kernel runs with `python3 benchmarks/phase18_gate.py verification/phase18/kernel-a.json verification/phase18/kernel-b.json`. The threshold check returns nonzero when the representative gain is unresolved.
