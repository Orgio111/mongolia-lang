# C10 Build Verification - Bounded CPU Optimization

**Verification date:** 2026-12-12 UTC
**Repository:** `Orgio111/mongolia-lang`
**Branch:** `security-remediation-20261209`
**Source baseline before evidence commit:** `394696f7764ea0be871b7a61ed4f042f99b5808a`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

The C10 checks qualify the existing bounded native CPU path. They do not qualify a general native compiler or every proposed SIMD target.

## Environment

| Component | Value |
|---|---|
| Rust/Cargo | `1.100.0` |
| Native C compiler | GCC `16.2.1` |
| LLVM/MLIR | `19.1.7`, external toolchain at `/home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin` |
| Host | Linux `7.3.8-1-cachyos-x86_64`, 13th Gen Intel(R) Core(TM) i5-13420H |
| CPU feature | AVX2 advertised by the host; forced baseline was also tested |
| Cargo isolation | `HOME=/home/arajim`, `CARGO_HOME=/tmp/mn-cargo`, `CARGO_TARGET_DIR=/tmp/mn-target-c10`, empty `RUSTFLAGS` and `RUSTC_WRAPPER` |

LLVM/MLIR binaries are external prerequisites and are intentionally not committed to the repository.

## Commands and results

| Command | Result | Evidence |
|---|---|---|
| `cargo build --locked --release -p mn-cli --features mlir` | `PASS` | Release CLI built in the isolated pinned environment. |
| `python3 scripts/phase16_mlir.py /tmp/mn-target-c10/release/mn /home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin` | `PASS` | 23 deterministic MLIR modules converted and executed against MNVM. |
| `python3 scripts/phase17_native.py /tmp/mn-target-c10/release/mn /home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin --all-levels` | `PASS` | 27 cases x 4 profiles matched MNVM status, stdout and stderr; ABI, ELF, cleanup, installation and failure checks passed. |
| `python3 scripts/phase18_kernel_check.py` | `PASS` | O0-O3 runtime-dispatch and forced-baseline lanes each passed 3,322 shape/input cases under ASan/UBSan. |
| `python3 benchmarks/phase18_gate.py verification/phase18/kernel-a.json verification/phase18/kernel-b.json` | `PASS` | Existing two-run strict 4x4 gate remains valid. |
| `python3 benchmarks/phase18_gate.py verification/c10/C10_CPU_BENCHMARK.json verification/c10/C10_CPU_BENCHMARK_2.json` | `PASS` | Two current samples passed the strict 4x4 gate with distinct seeds and identical host/toolchain identity. |
| `python3 -m json.tool COMPILER_FEATURE_REGISTRY.json` | `PASS` | Registry remains valid JSON after the C10 metadata update. |
| `python3 -m compileall -q scripts benchmarks` | `PASS` | Verification scripts compile. |

## Current benchmark evidence

Raw samples are committed in:

- `verification/c10/C10_CPU_BENCHMARK.json`, seed `21001`.
- `verification/c10/C10_CPU_BENCHMARK_2.json`, seed `21002`.

Median nanoseconds per call from the two runs:

| Run | Shape | Phase 17 | Phase 18 | Forced baseline | Explicit AVX2 build |
|---|---:|---:|---:|---:|---:|
| `21001` | 1x1 | 3.372918 | 3.599046 | 3.588613 | 3.643287 |
| `21001` | 2x2 | 7.068891 | 7.636181 | 8.143871 | 7.856515 |
| `21001` | 3x3 | 16.115845 | 16.972402 | 17.407466 | 16.675475 |
| `21001` | 4x4 | 29.243886 | 9.010894 | 10.177670 | 10.562157 |
| `21002` | 1x1 | 4.821913 | 4.941662 | 4.679675 | 5.248625 |
| `21002` | 2x2 | 8.015999 | 8.730794 | 8.613219 | 9.009238 |
| `21002` | 3x3 | 19.607129 | 20.776983 | 21.451644 | 20.602610 |
| `21002` | 4x4 | 41.985933 | 13.053396 | 15.120347 | 15.196059 |

The strict 4x4 gate passed in both runs. The explicit `-mavx2` translation-unit measurements were not faster than the runtime-dispatch samples on this host, so no unsupported AVX2 speedup claim is made. Runtime dispatch and forced fallback are qualified for correctness and bounded selection behavior, not as a universal hardware performance claim.

## Scope and residual gates

`PASS` applies to the bounded local Linux x86-64 CPU scope only. The following remain outside this evidence:

- Hosted GitHub Actions runtime evidence.
- Windows, macOS, AArch64 and WASM runtime qualification.
- Non-AVX2 physical host execution and controlled thermal/hardware-counter studies.
- General SIMD/vectorization across targets.
- Production PGO, LTO and persistent object-cache policy.
- Physical GPU/NPU and OpenVINO service qualification.
- Artifact signing and provenance.

The release decision remains:

```text
RELEASE GATE: HOLD
```
