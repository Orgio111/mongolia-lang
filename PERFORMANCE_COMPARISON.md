# Fresh recovery measurements

Linux x86-64, release build, pinned Rust 1.100.0, one permitted CPU. Process-local timings exclude frontend work from execution. Each sample averages 32 invocations. Five warmups and 20 retained batches, stage order rotated each batch. The tensor workload multiplies an 8×8 all-ones matrix sixteen times. The other workloads execute 64 arithmetic statements or calls.

| Workload | AST µs | Raw VM µs | Fused VM µs | MIR µs | Emit + encode µs | Load + verify µs | File bytes | Raw/fused dispatches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| integer | 7.883 | 10.373 | 8.989 | 45.337 | 21.959 | 17.948 | 10415 | 1029/836 |
| float | 8.889 | 10.333 | 9.434 | 45.490 | 23.452 | 19.061 | 10415 | 1029/836 |
| call | 11.242 | 10.558 | 9.296 | 16.804 | 8.342 | 6.779 | 4315 | 897/769 |
| matmul8 | 7.512 | 7.373 | 7.579 | 14.790 | 6.196 | 4.545 | 2657 | 261/197 |

Raw batches are in verification/recovery/performance.csv. Build with cargo build --release --workspace --locked, then run python3 scripts/recovery_bench.py TARGET_DIR. These are recovery measurements on one host. The historical Phase 12 measurements are not reused.
