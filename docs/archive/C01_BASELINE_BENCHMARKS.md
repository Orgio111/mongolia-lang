# C01 Baseline Benchmarks

**Evidence class:** HISTORICAL SNAPSHOT
**Result:** PASS for a historical local reproducibility baseline; rerun under current HEAD before using as current performance evidence
**Benchmark artifact HEAD:** `dbde0ae335b7dea6724a22741e12237bd3729767` (historical benchmark snapshot; not current source HEAD)
**Host:** 13th Gen Intel Core i5-13420H, Linux x86-64, CachyOS
**Python:** 3.13.15
**NumPy:** 2.2.6
**BLAS:** scipy-openblas 0.3.29

## 1. Method

The Phase 8 benchmark was rerun after adding the extracted Python runtime directory to `LD_LIBRARY_PATH`:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
# Historical loader path from the original benchmark environment; current OpenVINO qualification uses /tmp/mn-openvino-2025.4.0/openvino/libs.
LD_LIBRARY_PATH=/tmp/mn-python313/usr/lib:/tmp/mn-openvino-2025.4.0/runtime/lib/intel64:/tmp/mn-openvino-2025.4.0/runtime/3rdparty/tbb/lib \
/tmp/mn-openvino-venv313/bin/python scripts/phase8_benchmark.py \
> /tmp/mn-c01-phase8-benchmark.json
```

The benchmark used 10 warmup iterations and 30 samples. This command and its loader paths are retained as historical evidence, not a current environment setup. OpenBLAS and OMP were limited to one thread. The host governor was `powersave`; CPU affinity covered the observed 12 logical CPUs. These measurements are a local baseline, not a cross-platform performance claim.

## 2. Summary statistics

Times are nanoseconds per measured operation unless stated otherwise. `p5`, `p95`, and standard deviation are calculated by the benchmark script from the 30 samples.

| Workload | Median | P5 | P95 | Mean | Standard deviation |
|---|---:|---:|---:|---:|---:|
| Lexer | 265,683 ns | 253,770 ns | 300,110 ns | 274,647 ns | 39,297 ns |
| Parse 2,822 tokens | 149,658 ns | 148,289 ns | 180,003 ns | 154,881 ns | 11,967 ns |
| Check 32 matmuls | 64,690 ns | 61,645 ns | 86,506 ns | 69,660 ns | 13,887 ns |
| CLI startup/version | 1,159,774 ns | 736,800 ns | 2,950,705 ns | 1,390,022 ns | 666,177 ns |
| CLI check | 2,442,634 ns | 1,774,402 ns | 4,063,119 ns | 2,587,295 ns | 789,017 ns |
| Python one matmul | 257,564 ns | 249,453 ns | 322,973 ns | 267,715 ns | 24,604 ns |
| NumPy one matmul | 1,982 ns | 1,843 ns | 2,101 ns | 1,995 ns | 224 ns |
| Peak RSS | 3,338 KiB | 3,165 KiB | 3,468 KiB | 3,350 KiB | 99 KiB |

The Python/NumPy rows are comparison baselines from the same isolated environment. They are not claims of language superiority or inferiority; the workloads and execution layers are not equivalent to a compiled native kernel qualification.

## 3. Reproducibility metadata

| Item | Value |
|---|---|
| Warmup samples | 10 |
| Measured samples | 30 |
| Frontend fixture bytes | 15,162 |
| Frontend fixture tokens | 2,822 |
| Release executable bytes | 1,801,384 |
| Release executable SHA-256 | `1e8857bb84ead1b383ef53afc7dbe921b18776ac19a48541072d5fd39f98c677` |
| Cargo.lock SHA-256 recorded by benchmark | `11d36ed276d3ffcbab5c926436cdb0131f59be3f3bc46bbd4f8bc2f4a3800041` |
| `frontend.mn` fixture SHA-256 | `cbf56c195b697e01cda8f33f36e10cb080b42addc8a874e88f0356efe178cc2d` |
| `matmul.mn` fixture SHA-256 | `e2edc3136c41d4c437d4667fbc1baa48aa6813bd2df5139423830984b55dac11` |
| Rust | Benchmark artifact was generated under historical `rustc 1.102.0-nightly (3839a756d 2026-12-08)` |
| Cargo | Benchmark artifact was generated under historical `cargo 1.102.0-nightly (17f7fa48a 2026-12-05)` |
| Rust LLVM | 23.1.7 (historical benchmark environment) |
| Host memory | 16,063,048 KiB reported |
| CPU governor | `powersave` |
| Rust flags | empty |

## 4. Interpretation

- The benchmark is **PASS** as a repeatable historical local baseline because the corrected command completed and emitted structured JSON. It is not comparable to a future pinned-1.1000 benchmark without rerunning the benchmark under that toolchain.
- It does not qualify compiler performance across hosts, thermal states, architectures, or toolchains.
- It does not qualify native CPU performance, GPU performance, OpenVINO service performance, or v1.0 regression thresholds.
- The large difference between the Python-level and NumPy matmul rows is expected to include interpreter/Python call overhead and should not be used as a language ranking.
- Future benchmark changes must preserve fixture hashes, toolchain metadata, sample policy, and raw samples where a regression claim is made.

## 5. Limitations and follow-up

The initial system-Python run failed because NumPy was unavailable. The first isolated-Python retry failed because `libpython3.13.so.1.0` was not on the loader path. The final run succeeded with `/tmp/mn-python313/usr/lib` included in `LD_LIBRARY_PATH`; those failed attempts are environment diagnostics, not benchmark samples.

Cross-platform and controlled-hardware benchmark qualification remain open. Do not use this document as evidence that C01 completed the universal performance program.
