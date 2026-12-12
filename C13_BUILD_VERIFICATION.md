# C13 Build Verification - Bounded GPU and Device Qualification

**Verification date:** 2026-12-13 UTC
**Repository:** `Orgio111/mongolia-lang`
**Branch:** `security-remediation-20261209`
**Source baseline before C13 evidence:** `b44a577b829b1b614bc820a563cb9472e15fe401`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Toolchain:** Rust `1.100.0` from `rust-toolchain.toml`
**Cargo environment:** `HOME=/home/arajim`, `CARGO_HOME=/tmp/mn-cargo`, `CARGO_TARGET_DIR=/tmp/mn-target-c13`, empty `RUSTFLAGS` and `RUSTC_WRAPPER`
**Release gate:** `HOLD`

C13 qualifies the existing bounded device workers. It does not claim a general GPU compiler or release qualification.

## Environment

- GPU: NVIDIA GeForce RTX 4050 Laptop GPU
- NVIDIA driver: `620.85.02`
- Compute capability: `8.9`
- CUDA toolkit: `13.5.79`
- NVRTC: `/opt/cuda/lib64/libnvrtc.so.13`
- Sanitizer: `/opt/cuda/bin/compute-sanitizer`
- CUDA architecture used for PTX: `compute_89`
- WebGPU Python module: unavailable (`ModuleNotFoundError: No module named 'wgpu'`)

## Commands and results

| Command/check | Result | Evidence and boundary |
|---|---|---|
| `cargo build --workspace --locked` | `PASS` | Debug workspace build completed in isolated C13 target directory. |
| `cargo build --workspace --release --locked` | `PASS` | Release workspace build completed. |
| `bash tools/cuda/check_host.sh /tmp/mn-target-c13/debug/mn` | `PASS` | CPU driver-double parity, bilingual error diagnostics, budget/device failures, cleanup, and 8 independent worker processes passed. The script is now executable in Git. |
| `g++ ... tools/cuda/worker.cpp ...` | `PASS` | CUDA worker compiled with GCC C++17 warnings as errors. |
| `CUDA_ARCH=compute_89 ... compile_ptx.py` | `PASS` | Strict f64 PTX generated with external NVRTC. |
| English `examples/matmul.mn`, CUDA vs VM | `PASS` | Physical RTX 4050 output matched VM output byte-for-byte. |
| Mongolian `examples/matmul_mn.mn`, CUDA vs VM | `PASS` | Physical RTX 4050 output matched VM output byte-for-byte. |
| Rectangular `2x3 @ 3x2`, CUDA vs VM | `PASS` | Physical output `[[58.0, 64.0], [139.0, 154.0]]` matched. |
| Physical six-operation f64 program | `PASS` | Add, subtract, multiply, divide, matmul, and sum matched VM. Exceptional signed-zero input was exercised. |
| Direct worker protocol | `PASS` | Partial element workload with 65 cells, rectangular matmul, sum, truncated/extra/malformed requests. Failures returned nonzero with no stdout. |
| Physical budget/device failures | `PASS` | `MN_CUDA_BUDGET_BYTES=95` and `MN_CUDA_DEVICE=1` returned nonzero `E_CUDA` diagnostics and no stdout. |
| `compute-sanitizer --tool memcheck` | `PASS` | Physical RTX 4050 six-operation workload completed with `ERROR SUMMARY: 0 errors`; matmul workload also completed with zero errors. |
| `python3 tools/webgpu/conformance.py /tmp/mn-target-c13/release/mn` | `BLOCKED` | Worker import failed because Python `wgpu` is not installed. No WebGPU pass is claimed. |
| WebGPU `--probe` | `BLOCKED` | `ModuleNotFoundError: No module named 'wgpu'`; no adapter evidence. |

## Focused C13 scope

The current source dispatches CUDA for f64 elementwise arithmetic, rectangular matmul, and sum. The current WebGPU worker supports transpose only. `crates/mn-core/src/engine/device.rs` validates exact worker output length, rejects extra stdout, kills a worker after transfer failure, waits for process termination, and maps worker errors to backend-specific diagnostics.

`tools/cuda/check_host.sh` was mode-fixed from `0644` to `0755`; no runtime implementation change was needed for the verified CUDA defect set.

## Not claimed

- General GPU compilation or arbitrary CUDA kernels.
- f32, N-dimensional tensors, persistent device residency, stream overlap, context reuse, device-loss recovery, aggregate VRAM quotas, or hardware performance claims.
- Native hardware WebGPU or browser WebGPU.
- Intel NPU execution.
- Distributed OpenVINO service behavior.
- Hosted GitHub Actions runtime.
- Windows/macOS/AArch64/WASM runtime qualification.
- Artifact signing or provenance.

## Decision

The bounded physical CUDA lane is qualified for the recorded Linux RTX 4050 workloads. WebGPU remains blocked by a missing external Python dependency. General GPU/device support remains `IMPLEMENTED_PARTIAL`, and the project remains:

```text
RELEASE GATE: HOLD
```
