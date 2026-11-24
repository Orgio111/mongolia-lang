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
