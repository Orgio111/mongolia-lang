# NEXUS Hardware Capability Matrix (N00)

Every row is runtime-detect → verify → dispatch. Nothing here may be assumed
from the model name alone (§4, §5). "Verified" below = directly probed in N00.

## CPU — Intel Core i5-13420H (13th Gen, family 6 model 186 step 2)

| Capability | Status | Evidence |
|---|---|---|
| SSE2 / SSSE3 / SSE4.1 / SSE4.2 | VERIFIED (presence) | `/proc/cpuinfo` flags |
| AVX / AVX2 | VERIFIED (presence) | `/proc/cpuinfo` flags |
| FMA | VERIFIED (presence) | `/proc/cpuinfo` flags |
| AVX-VNNI (`vpdpbusd`) | VERIFIED (presence) | `avx_vnni` flag; kernel micro-benchmark is N08.5 gate |
| F16C, BMI1, BMI2, POPCNT | VERIFIED (presence) | flags |
| OSXSAVE + XGETBV (YMM state) | VERIFIED (flags `xsave/xgetbv1`) | full XSAVE check still required in N08.1 before executing YMM code |
| AVX-512 / AMX / AVX512-VNNI | ABSENT (do not use) | flags absent; §4.1 forbids assuming |
| Topology 4P+4E | PRESENT (OS: 8 cores/12 threads) | P/E affinity mapping requires privileged info at N08.7 — benchmark as policy, never rule |
| Caches L1d 320K / L1i 384K / L2 7M / L3 12M | VERIFIED | `lscpu` |

## GPU — NVIDIA GeForce RTX 4050 Laptop, CC 8.9 (Ada Lovelace, SM 89)

| Capability | Status | Evidence |
|---|---|---|
| sm_89 target compiles | VERIFIED | `nvcc -arch=sm_89` probe exit 0 |
| CUDA toolkit / driver | VERIFIED | nvcc 13.5.79; driver 620.85.02 |
| VRAM 6141 MiB total | VERIFIED | `nvidia-smi` |
| BF16 Tensor Core GEMM | NOT_PROBED → N09.4 gate | must probe cuBLASLt algo availability; never assume |
| FP16 Tensor Core GEMM | NOT_PROBED → N09.4 gate | same |
| TF32 | NOT_PROBED → N10 gate | disabled in strict mode |
| INT8 GEMM modes | NOT_PROBED → N09.4 gate | operand-signedness rules apply |
| CUDA Graphs, streams, events, pools | NOT_PROBED → N09.x gates | persistent runtime required first |
| Power limit | UNAVAILABLE via query (`[N/A]`) | record as unknown, do not invent |
| Temperature | VERIFIED 45.56 °C at capture | telemetry may fluctuate; N09.8 |

## System

| Capability | Value | Note |
|---|---|---|
| RAM | 15.7 GiB total, 4.5 GiB available at capture | budget ≤10 GiB process (§9.2) |
| Swap | 21.9 GiB (14.4 used) | emergency only (§4.3) |
| SSD /home | 235 GiB total, 126 GiB available | keep ≥20 GiB free (§9.3) |
| OS/kernel | Linux 7.3.8-1-cachyos x86_64 | distribution-agnostic code required |

## Dispatch contract (binding for N08/N09)

1. Detect at runtime (CPUID + OSXSAVE/XGETBV for CPU; driver queries for GPU).
2. Execute scalar/portable reference first; specialized kernel must match within
   documented tolerance before being selectable.
3. `${...}` illegal-instruction prevention: feature test precedes every
   specialized call; no `target-cpu=native` in portable artifacts.
4. Record everything: failed probe = capability `false`, never a crash and
   never a silent fallback that hides the failure (§3).
