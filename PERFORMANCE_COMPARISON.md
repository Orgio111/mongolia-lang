# Phase 13 performance comparison

Rebuilt the recovered Phase 12 parent and Phase 13 on the same Linux x86-64 host with pinned Rust 1.100.0 and the Cargo release profile. /proc/cpuinfo identifies an AMD EPYC 7763. These local measurements include scheduling noise. No throughput claim extends beyond the measured workloads.

## CLI medians

Wall time in milliseconds. The paired script pins an available CPU, alternates executable order, discards four warm-ups and records 30 samples per operation. Compilation writes an image. Standalone execution reads the previously saved file in a fresh process.

| Workload | Parent check | Phase 13 check | Parent compile | Phase 13 compile | Parent exec | Phase 13 exec |
|---|---:|---:|---:|---:|---:|---:|
| monomorphic | 1.089 | 1.135 | 1.039 | 1.086 | 1.080 | 1.048 |
| legacy_dispatch | 1.117 | 1.249 | 1.254 | 1.339 | 1.107 | 1.079 |
| legacy_tensor | 1.190 | 1.239 | 1.416 | 1.506 | 1.134 | 1.181 |
| generic | — | 1.092 | — | 1.131 | — | 1.060 |
| collection | — | 1.060 | — | 1.069 | — | 1.061 |
| string | — | 1.087 | — | 1.138 | — | 1.071 |
| project | — | 1.191 | — | 1.318 | — | 1.071 |

Generic identity generated 346 bytes of bytecode versus 172 for monomorphic identity. Identical legacy dispatch and tensor images were 8,475 and 10,829 bytes respectively with both compilers. The two-file project with imports generated 1,147 bytes. Legacy dispatch median peak compiler RSS rose from 1,368 to 1,792 KiB. The paired release binaries grew from 970,656 to 1,387,360 bytes. Separately remapped artifacts for reproducibility can differ in size from these measured binaries.

## In-process optimized VM

Median ns per precompiled workload. The same release harness runs 32 executions per timed batch, discards five batches and retains 20. Parsing and file I/O are outside the timed execution loop.

| Workload | Parent | Phase 13 | Change in time |
|---|---:|---:|---:|
| integer | 8,559.0 | 9,686.5 | +13.2% |
| float | 8,615.5 | 8,990.0 | +4.3% |
| call | 9,411.5 | 9,732.5 | +3.4% |
| matmul8 | 7,086.0 | 7,380.5 | +4.2% |

All four optimized VM workload medians rose in this run. The integer workload showed the largest relative regression. The raw files include the AST backend, both VM modes, instruction counts, MIR lowering, encoding and decoding. Profile value size, dispatch and frame costs before generalizing the cause.

## Phase 13 frontend

For the two-source trait/square fixture, medians after five warm-ups over 30 samples were 4.894 µs for parsing the already lexed template and constructing concrete candidates, 4.939 µs for linking and resolving the prepared units, 2.224 µs for validation/HIR, and 20.473 µs for the in-memory source loader plus frontend. These stages have distinct input boundaries. The legacy compiler cannot compile this workload. The in-memory loader metric includes parsing and resolution and excludes disk reads.

## Reproduction

Run the following from the candidate checkout with a release build at target/release and the separately built recovered parent at ../p13-base-target/release. Raw samples, RSS measurements, BLAS configuration, flags and fixture hashes are under verification/phase13.

~~~sh
python scripts/phase13_benchmark.py ../p13-base-target/release/mn target/release/mn
python scripts/recovery_bench.py ../p13-base-target
python scripts/recovery_bench.py target
cargo test -p mn-core --release --locked phase13_stage_samples -- --ignored --nocapture
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/phase8_benchmark.py
~~~
