<<<<<<< Updated upstream
# Phase 11 compiler cost on the Phase 10 fixture

Both versions used Rust 1.100.0 and the same 15,162-byte frontend fixture. The pair ran on one Linux CPU with warm file caches, alternating AB/BA across six batches. Figures are medians of batch medians. In-process times include construction and exclude destruction of the final result. CLI time includes startup and file loading. Separate wait4 measurements record maximum resident set size of the check process. These are compiler measurements; the program itself did not run.

| Observation | Phase 10 | Phase 11 | Difference |
|---|---:|---:|---:|
| Validate a parsed AST | 40.654 µs | 57.098 µs | +40.5% |
| Lex, parse and validate | 258.534 µs | 269.942 µs | +4.4% |
| Complete mn check process | 1.746 ms | 1.756 ms | +0.6% |
| Peak process RSS | 1,636.000 KiB | 1,680.000 KiB | +2.7% |

In the separate release-only stage probe, median resolution + inference + HIR construction was 42.90 µs; independent verifier traversal was 7.98 µs. Type inference and HIR construction share a traversal, so their timings cannot be independently attributed. The Phase 10 validation measurement includes its name resolution and type checker. Phase 10 has no HIR generation or verifier stage.

The retained typed operations and verification pass add measurable semantic cost. The checker shares one function-ID/signature table between lowering and the AST oracle and emits operations in postorder without a second unresolved tree. Future optimization work should profile operation storage and allocations before changing this boundary. No cross-hardware or runtime speed claim follows.

Reproduce by building each workspace with cargo build --release --locked --workspace in separate target directories. From the candidate root run python3 scripts/phase11_compare.py BASE_TARGET CANDIDATE_TARGET. The script compiles the same Rust driver against each library, discards ten of 60 in-process observations and five of 20 CLI/RSS observations per batch. Run the ignored release test phase11_stage_times for the candidate stage breakdown (ten warmups, fifty samples). See verification/phase11/performance.json and cmd-10.log. Other host load and CPU frequency were uncontrolled.
=======
<<<<<<< HEAD
## Phase 25 qualification

See V1_PERFORMANCE_BASELINE.md for Phase 24/25 CPU fixture observations and the separate compiler regression gate.

## Phase 24 development

See LLM_BENCHMARK_REPORT.md for the measured CPU reference workload. Earlier phases contain no identical decoder benchmark for a speed comparison.

# Phase 18 · CPU performance comparison

Phase 17 and Phase 18 ran on the same AMD EPYC 9V74 virtual host, pinned to logical CPU 0. Strict 4×4 row-major f64 multiplication met the local improvement criterion in both runs. Each timing includes a changing input and a consumed output. Full-program launch, compilation and memory traversal use separate measurements.

| Shape | Phase 17 ns A / B | Phase 18 ns A / B | 95% paired speed ratio A / B | OpenBLAS ns A / B |
| --- | ---: | ---: | --- | ---: |
| 1×1 | 4.48 / 4.02 | 4.39 / 4.35 | 0.98–1.06 / 0.92–0.97 | 47.02 / 47.07 |
| 2×2 | 8.55 / 8.65 | 8.53 / 8.65 | 0.95–1.01 / 0.94–1.03 | 50.13 / 51.34 |
| 3×3 | 19.10 / 20.68 | 20.75 / 22.47 | 0.90–1.04 / 0.80–0.98 | 67.02 / 71.51 |
| 4×4 | 42.30 / 42.89 | 11.74 / 11.88 | 3.46–3.77 / 3.11–3.74 | 66.85 / 68.49 |

Small shapes do not inherit the 4×4 improvement. The 3×3 median regressed in both blocks, and 1×1 regressed in block B. All remained below the 10% small-kernel median investigation threshold in these two runs. The exact linked library hash, ISA trials, paired samples, seed and consumed checksums are in verification/phase18/kernel-{a,b}.json. BLAS comparisons here cover only tiny resident matrices.

Streaming run 18001 traversed 192 MiB in 54.05 ms on Phase 17 and 37.64 ms on Phase 18 (median of nine processes).
Streaming run 18002 traversed 192 MiB in 50.61 ms on Phase 17 and 36.43 ms on Phase 18 (median of nine processes).

| Program / backend | Build ms 17 → 18 | Execution ms 17 → 18 | Build peak KiB 17 → 18 | Execution peak KiB 17 → 18 | Artifact bytes 17 → 18 |
| --- | ---: | ---: | ---: | ---: | ---: |
| startup / native | 327.701 → 390.293 | 0.886 → 1.024 | 130756 → 131480 | 13568 → 13568 | 4490392 → 4496736 |
| scalar / native | 349.449 → 368.782 | 1.018 → 1.128 | 131604 → 131480 | 13568 → 13568 | 4511784 → 4518104 |
| branches / native | 314.323 → 398.681 | 0.800 → 0.835 | 130944 → 130952 | 13568 → 13568 | 4497568 → 4502872 |
| matmul / native | 307.745 → 319.504 | 0.788 → 0.827 | 131672 → 131492 | 13568 → 13568 | 4521312 → 4527632 |
| utf8 / vm | 0.917 → 0.971 | 0.835 → 0.828 | 13568 → 13568 | 13696 → 13696 | 3710 → 3710 |
| collections / vm | 0.877 → 0.892 | 0.843 → 0.836 | 13696 → 13696 | 13696 → 13696 | 144 → 144 |
| memory / vm | 1.004 → 1.036 | 1.036 → 1.010 | 13696 → 13696 | 13696 → 13696 | 2905 → 2905 |

Program thresholds flagged: startup execute time +15.6%, branches compile time +26.8%. All timing samples are startup-inclusive. Small program-level deltas are sensitive to host scheduling. The kernel measurement does not translate into an equivalent overall application speedup. RSS is the wait4 child high-water mark, with limited resolution at startup.

Independent program-suite repeat, with the same workload order seed and a new set of processes:

programs.json: startup execute +15.6% (paired time ratio CI 1.02–1.20), branches compile +26.8% (paired time ratio CI 1.15–1.38).

programs-repeat.json: startup execute +4.4% (paired time ratio CI 1.02–1.14), branches compile +7.6% (paired time ratio CI 0.96–1.08).

Treat threshold crossings as open release investigations. The instrumented stage trial identifies tool startup, bridge compilation and Rust compile/link as candidates for follow-up; it cannot attribute these deltas conclusively.

Build-stage trial, fresh bridge: median 795.9 ms instrumented total, 56.58 ms bridge step and 176.4 ms Rust compile/link. Timing wrappers add overhead. The Rust subprocess time includes linking.
Build-stage trial, warm private reuse: median 680.5 ms instrumented total, 0.36 ms bridge step and 162.3 ms Rust compile/link. Timing wrappers add overhead. The Rust subprocess time includes linking.

| Matmul bridge experiment | ELF bytes | Single build ms | Median full program launch ms |
| --- | ---: | ---: | ---: |
| baseline | 4527632 | 405.0 | 1.033 |
| generate | 4545360 | 359.4 | 0.870 |
| use | 4527656 | 357.5 | 0.846 |
| lto | 4482848 | 431.2 | 0.840 |
| thin | 4528976 | 379.6 | 0.892 |

The PGO profile was consumed, missing profiles were rejected, and the use/LTO/ThinLTO variants matched MNVM on held-out input. The measurements are exploratory; instrumented launch cost, small sample sizes, linker choice and workload specificity preclude making any variant the default. The profile and link trials apply to the native bridge only.

See BENCHMARK_SUITE.md for rerun commands, PERFORMANCE_REGRESSION_POLICY.md for limits, and verification/phase18 for raw data. The time measurements do not establish cross-host performance.

# Phase 17 · native CPU versus MNVM

Linux x86-64, INTEL(R) XEON(R) PLATINUM 8573C, logical CPU 0. Each observation starts a process. Ten warmups precede 30 measured trials per operation. The executable profile is release. Compiler and Phase 16 reference binary SHA-256 values, fixture hashes, raw durations, high-water RSS and bootstrap median confidence intervals are in verification/phase17/benchmark.json. The preserved Phase 16 reference binary was measured on this host alongside the new compiler.

| Fixture | Build native / bytecode, ms | Execute native / bytecode, ms | Phase 16 bytecode execution, ms | Full source → VM output, ms | Native / bytecode bytes | Peak native build RSS, KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| startup | 359.52 / 1.27 | 1.18 / 1.32 | 1.18 | 1.30 | 4,490,392 / 40 | 130,776 |
| scalar | 376.25 / 1.41 | 1.17 / 1.23 | 1.27 | 1.47 | 4,511,784 / 3,448 | 131,544 |
| matmul | 364.83 / 1.32 | 1.14 / 1.32 | 1.28 | 1.38 | 4,520,720 / 480 | 130,776 |

The scalar fixture observes the end result of 40 source-level integer additions. Effective rates including launch are 34,161 source additions/s for native and 32,582 for MNVM. Constant folding can remove machine instructions. This workload does not measure sustained hardware arithmetic throughput. Native matrix build plus execution takes roughly 366.0 ms using the sum of the two stage medians; a prebuilt executable avoids that build cost.

Native compilation and self-contained application sizes cost substantially more than bytecode on these fixtures. The bytecode comparison requires an installed mn runtime. Differences in execution latency must be read against the confidence intervals and shared-host variability. Peak RSS uses Linux wait4 and includes the high-water mark of waited-for subprocesses; it is not a simultaneous process-tree sum. No power/frequency control was available. These measurements do not establish a general speedup or tuned BLAS comparison.

Reproduce from the repository root using the feature-enabled release binary and the preserved Phase 16 binary:

```sh
python3 benchmarks/phase17_native.py target/native-install/bin/mn /usr/lib/llvm-19/bin --phase16 /path/to/phase16/mn
```

Historical Phase 16 measurements follow.

# Phase 16 CPU compilation measurements

| Fixture | Phase 15 check, ms | Phase 16 check, ms | Verified emit, ms | Convert existing IR, ms | Verified emit peak RSS, KiB | High / LLVM dialect bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| matmul.mn | 2.31 (1.46–2.33) | 2.31 (1.28–2.37) | 37.13 (36.46–39.55) | 21.08 (19.32–23.33) | 51,904 | 6361 / 1549 |
| phase13/nominal.mn | 1.58 (1.30–2.57) | 2.16 (1.38–2.43) | 39.22 (38.27–39.41) | 21.97 (21.43–23.04) | 52,092 | 4487 / 3870 |
| mixed_syntax.mn | 2.26 (1.26–2.44) | 2.37 (2.26–2.54) | 39.94 (36.36–47.81) | 22.70 (20.74–24.23) | 51,232 | 1508 / 1061 |

The intervals are 95% bootstrap intervals for the median. Frontend comparison intervals overlap in all three cases. The new emit command pays for frontend checking, MIR lowering, text emission, verifier version discovery and starting the external verifier. Conversion measures a separate invocation on an existing high-level module. There is no parent emit command for a like-for-like timing. IR sizes count returned textual bytes; the second figure uses the converter's default printer, which omits debug locations.

Nine measured rounds follow one warm-up on a single allowed CPU, with a fixed shuffled operation order and seed 16003. Each latency includes process startup. Each RSS trial uses the Linux wait4 wrapper in benchmarks/peak_rss.c around a separate invocation. RSS is the reported maximum, not a sum across concurrently resident processes. The runner resamples the nine observations 2,000 times. Host contention, caches and frequency were uncontrolled. The results characterize these small programs. They establish no native execution speedup.

The host was Linux 6.18.57, glibc 2.41, AMD EPYC 9V74, CPU 0, Rust 1.100.0 and Debian LLVM 19.1.7. Build the Phase 15 parent and Phase 16 feature candidate with locked release builds, then run:

```sh
python3 scripts/phase16_benchmark.py /path/to/phase15/target/release/mn target/release/mn /usr/lib/llvm-19/bin
```

Raw samples, verifier-only timings, peak RSS intervals, compiler hashes and source hashes are in verification/phase16/benchmark.json. Phase 15's training benchmark and measurements remain available at its commit.

## Phase 20 development checkpoint

Physical GPU profiling was unavailable. No measured comparison for allocator overhead, transfer throughput, event latency, fragmentation or VRAM. The host driver double supplies correctness evidence only.

## Phase 21

Release CLI, 2×2 f64 transpose, Mesa llvmpipe LLVM 19.1.7. One warmup and five
fresh process runs per backend. Includes parsing, startup, device initialization,
shader compilation, transfer and readback. No isolated kernel or hardware measurement.
vm median_ms 1.354 samples_ms [1.354, 1.241, 1.272, 1.749, 1.384]
webgpu median_ms 1033.474 samples_ms [1039.645, 1123.614, 962.876, 999.791, 1033.474]

## Phase 22

Release protocol harness end-to-end milliseconds (two server processes per invocation, first value warmup). Includes Python startup and I/O; no per-edit latency claim.
[47.13, 49.24, 45.29, 44.42, 45.78, 47.47]
=======
# Phase 11 compiler cost on the Phase 10 fixture

Both versions used Rust 1.100.0 and the same 15,162-byte frontend fixture. The pair ran on one Linux CPU with warm file caches, alternating AB/BA across six batches. Figures are medians of batch medians. In-process times include construction and exclude destruction of the final result. CLI time includes startup and file loading. Separate wait4 measurements record maximum resident set size of the check process. These are compiler measurements; the program itself did not run.

| Observation | Phase 10 | Phase 11 | Difference |
|---|---:|---:|---:|
| Validate a parsed AST | 40.654 µs | 57.098 µs | +40.5% |
| Lex, parse and validate | 258.534 µs | 269.942 µs | +4.4% |
| Complete mn check process | 1.746 ms | 1.756 ms | +0.6% |
| Peak process RSS | 1,636.000 KiB | 1,680.000 KiB | +2.7% |

In the separate release-only stage probe, median resolution + inference + HIR construction was 42.90 µs; independent verifier traversal was 7.98 µs. Type inference and HIR construction share a traversal, so their timings cannot be independently attributed. The Phase 10 validation measurement includes its name resolution and type checker. Phase 10 has no HIR generation or verifier stage.

The retained typed operations and verification pass add measurable semantic cost. The checker shares one function-ID/signature table between lowering and the AST oracle and emits operations in postorder without a second unresolved tree. Future optimization work should profile operation storage and allocations before changing this boundary. No cross-hardware or runtime speed claim follows.

Reproduce by building each workspace with cargo build --release --locked --workspace in separate target directories. From the candidate root run python3 scripts/phase11_compare.py BASE_TARGET CANDIDATE_TARGET. The script compiles the same Rust driver against each library, discards ten of 60 in-process observations and five of 20 CLI/RSS observations per batch. Run the ignored release test phase11_stage_times for the candidate stage breakdown (ten warmups, fifty samples). See verification/phase11/performance.json and cmd-10.log. Other host load and CPU frequency were uncontrolled.
>>>>>>> 5eef5308bfb3846067873443bfd2537afb9974fe
>>>>>>> Stashed changes
