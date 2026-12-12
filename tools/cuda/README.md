# Experimental Phase 19 CUDA worker

Target: Linux x86-64, little endian, NVIDIA device 0, with a driver accepting the generated PTX. Compile for the installed device's compute capability. Install the helper and PTX alongside the trusted CLI binary. From the repository root:

```sh
cargo build --release --workspace --locked
g++ -std=c++17 -O2 tools/cuda/worker.cpp -ldl -o target/release/mn-cuda-worker
# Set the loader path and choose an architecture supported by the installed GPU.
LD_LIBRARY_PATH=/opt/cuda/lib64 \
NVRTC_LIBRARY=/opt/cuda/lib64/libnvrtc.so.13 \
CUDA_ARCH=compute_89 \
python3 tools/cuda/compile_ptx.py target/release/mn19.ptx
target/release/mn run examples/matmul.mn --backend cuda
```

`NVRTC_LIBRARY` and `CUDA_ARCH` are optional. Without them, the helper uses the system
`libnvrtc` and defaults to `compute_75` for compatibility. The generated PTX must match
the GPU/driver qualification being run. The repository does not vendor CUDA or PTX.

Offline tools previously exercised here: NVRTC 12.4.127, compute_75 PTX, ptxas 12.4.131 targeting sm_75.
The ordinary interpreter and VM use their existing CPU paths. Selecting CUDA offloads f64 tensor addition,
subtraction, multiplication, division, matrix multiplication and sum. Scalars, control flow and other
builtins still execute in MNVM. The verifier and instruction, tensor and arithmetic budgets precede dispatch.

Each offload synchronously starts a worker. Stdin carries MNG1, four little-endian u32 values
(opcode, rows, inner, cols), followed by contiguous little-endian f64 left and right operands.
Sum omits the right operand. A successful worker writes only the exact result bytes to stdout and exits zero.
The worker validates dimensions, work, complete input and EOF, then creates a context, uploads inputs,
launches, synchronizes, downloads, and releases resources. Worker process exit tears down its context on failure.
Errors surface at the VM instruction span. Install the CLI, worker, PTX and driver in trusted locations.
Process isolation supplies cleanup, not a sandbox or execution deadline.

The test driver under tools/cuda simulates dispatch on the CPU. Run tools/cuda/check_host.sh after cargo build.
Do not install the test driver. Physical qualification requires same-workload VM comparisons on a named GPU,
including non-square matmul, partial blocks, strict reduction, exceptional floating values, OOM, device loss
and cleanup. Record driver, toolkit, GPU identity, warmups, repetitions, kernel and transfer times, end-to-end
latency and peak VRAM before publishing performance figures. This development backend creates one context per
operation. Device residency, f32, stream overlap and context reuse remain open.
