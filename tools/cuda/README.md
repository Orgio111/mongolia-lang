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

`nvidia-smi` was available on the last local qualification host (`NVIDIA GeForce RTX 4050 Laptop GPU`, driver
`620.85.02`, compute capability `8.9`). The CUDA Driver API was initialized successfully there before any GPU test.
The repository does not vendor CUDA or PTX. BF16/FP16 WMMA Tensor-Core matmul kernels (`mn19_matmul_bf16`/`mn19_matmul_fp16` in `strict_f64.cu`, f32 accumulation) are verified on this host's RTX 4050 Laptop (sm_89) against the CPU references; see `crates/mn-core/tests/n09.rs`.

`NVRTC_LIBRARY` and `CUDA_ARCH` are optional. Without them, the helper uses the system
`libnvrtc` and defaults to `compute_89` (required: the BF16 WMMA fragments in `strict_f64.cu` are rejected at `compute_75`). The generated PTX must match
the GPU/driver qualification being run. The repository does not vendor CUDA or PTX.

Offline tools previously exercised here: NVRTC 12.4.127, compute_75 PTX, ptxas 12.4.131 targeting sm_75.
The ordinary interpreter and VM use their existing CPU paths. Selecting CUDA offloads f64 tensor addition,
subtraction, multiplication, division, matrix multiplication and sum. Scalars, control flow and other
builtins still execute in MNVM. The verifier and instruction, tensor and arithmetic budgets precede dispatch.

## MNG2 session wire format

`run_cuda` now opens one MNG2 worker session immediately and reuses that child for every tensor
operation in that run. A run with no tensor operation still starts the session and fails if CUDA cannot be
initialized. There is no CPU fallback: any worker, transport, framing or GPU failure surfaces as `E_CUDA`.

Device operands use a session-resident buffer pool (`BufferPool` in `worker.cpp`, keyed by byte size, up to 3 slots): buffers are reused across operations within one session and freed at session close, not allocated/freed per operation. Each `call_cuda` still starts a fresh session.

Client to worker, after `MNG2`:

1. Handshake: `u32` payload length `16`, then four zero `u32` values. The worker responds
   `u32(1)`, status `0`, and no payload.
2. Operation: `u32` payload length `16 + (left + right) * 8`, then a 16-byte header
   containing the little-endian `u32` opcode, rows, inner and cols, then contiguous little-endian f64
   left and right operands. Sum omits the right operand.
3. Close: `u32(0)`. The worker destroys its stream, event, module and context, responds
   `u32(1)`, status `0`, and exits only after that response is flushed.

Worker to client responses are `u32` payload length, one status byte, then payload:

- Status `0` means a successful result; the payload is exactly `count * 8` f64 bytes. A mismatch is rejected
  before any result cell is returned.
- Status `1` means worker failure; the payload is at most 4096 bytes of UTF-8 text.

MNG1 remains the historical one-request pipe format for the portable WebGPU worker and one-shot helpers.
The MNG1 path carries `MNG1`, the same 16-byte header and operand bytes, and writes only exact result bytes
before exiting zero. `Worker::Cuda(&Session)` now carries the persistent session; the existing builtin guards
still reject unsupported dynamic-rank tensor CUDA dispatch before worker startup.

## Bounds, deadlines and cleanup

Tensor extents use the same 1,000,000-element limit as the VM, matrix work is limited to 1,000,000 multiply
operations, request frames are capped at 16 MiB + 16 bytes, responses at 8 MiB + 1 byte, and worker error text
at 4096 bytes. `MN_CUDA_BUDGET_BYTES` remains the f64 payload budget (default 24,000,000 bytes).

`MN_CUDA_WORKER_TIMEOUT_MS` bounds one handshake, operation or close transaction, including pipe writes and
response reads. It defaults to `30000` and must parse as an integer from `1` through `300000`. On timeout the
worker is killed and reaped; a session that fails is not reused. Resource cleanup happens on success and on
error: one worker owns one context, module, stream and event per `run_cuda`, while device buffers are released
after every operation. SIGKILL and unrecoverable driver waits tear down the context with the process, but do
not supply an execution deadline or real-time guarantee.

The test driver under tools/cuda simulates dispatch on the CPU. Run tools/cuda/check_host.sh after cargo build.
Do not install the test driver. `crates/mn-core/tests/cuda_session.rs` exercises multi-operation sessions,
worker rejection, truncated/oversized responses, hung workers and broken children with a CPU-only fake worker.
The ignored `cuda_matmul_matches_cpu_reference` test requires an installed `MN_CUDA_WORKER` and matching PTX.

Physical qualification requires same-workload VM comparisons on a named GPU, including non-square matmul,
partial blocks, strict reduction, exceptional floating values, OOM, device loss and cleanup. Record driver,
toolkit, GPU identity, warmups, repetitions, kernel and transfer times, end-to-end latency and peak VRAM before
publishing performance figures. Device residency, f32, stream overlap and cross-run context reuse remain open.
