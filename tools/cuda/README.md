# Experimental Phase 19 CUDA worker

Target: Linux x86-64, little endian, NVIDIA device 0, with a driver accepting the generated PTX. Compile for the installed device's compute capability. Install the helper and PTX alongside the trusted CLI binary. From the repository root:

```sh
cargo build --release --workspace --locked
g++ -std=c++17 -O2 -I/opt/cuda/include tools/cuda/worker.cpp -ldl -o target/release/mn-cuda-worker
# Set the loader path and choose an architecture supported by the installed GPU.
LD_LIBRARY_PATH=/opt/cuda/lib64 \
NVRTC_LIBRARY=/opt/cuda/lib64/libnvrtc.so.13 \
CUDA_ARCH=compute_89 \
python3 tools/cuda/compile_ptx.py target/release/mn19.ptx
target/release/mn run examples/matmul.mn --backend cuda
```

`nvidia-smi` was available on the last local qualification host (`NVIDIA GeForce RTX 4050 Laptop GPU`, driver
`620.85.02`, compute capability `8.9`). The CUDA Driver API was initialized successfully there before any GPU test.
Precompiled Linux x86-64 `sm_89` reference artifacts (`tools/cuda/mn-cuda-worker`, `tools/cuda/mn19.ptx`) are currently checked into `tools/cuda/` for historical reference; live GPU qualification must always rebuild the matching worker and PTX from source rather than relying on historical binaries. BF16/FP16 WMMA Tensor-Core matmul kernels (`mn19_matmul_bf16`/`mn19_matmul_fp16` in `strict_f64.cu`, f32 accumulation) are verified on this host's RTX 4050 Laptop (sm_89) against the CPU references; see `crates/mn-core/tests/n09.rs`.

`NVRTC_LIBRARY` and `CUDA_ARCH` are optional. Without them, the helper uses the system
`libnvrtc` and defaults to `compute_89` (required: the BF16 WMMA fragments in `strict_f64.cu` are rejected at `compute_75`). The generated PTX must match
the GPU/driver qualification being run; rebuild both `mn-cuda-worker` and `mn19.ptx` together for any target GPU.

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
error: one worker owns one context, module, stream and event per `run_cuda`, while cached buffers are released
at session close. SIGKILL and unrecoverable driver waits tear down the context with the process, but do
not supply an execution deadline or real-time guarantee.

The test driver under tools/cuda simulates dispatch on the CPU. Run tools/cuda/check_host.sh after cargo build.
Do not install the test driver. `crates/mn-core/tests/cuda_session.rs` exercises multi-operation sessions,
worker rejection, truncated/oversized responses, hung workers and broken children with a CPU-only fake worker.
The ignored `cuda_matmul_matches_cpu_reference` test requires an installed `MN_CUDA_WORKER` and matching PTX.

Physical qualification requires same-workload VM comparisons on a named GPU, including non-square matmul,
partial blocks, strict reduction, exceptional floating values, OOM, device loss and cleanup. Record driver,
toolkit, GPU identity, warmups, repetitions, kernel and transfer times, end-to-end latency and peak VRAM before
publishing performance figures. Automatic VM residency, f32, stream overlap and cross-run context reuse remain open.

## Explicit tensor residency (N09, MNG3)

`mn_core::engine::resident::ResidentSession::new(worker_path)` starts a separate worker
on little-endian Unix (worker: Linux x86-64). `upload(rows, cols, &[f64])` creates a
row-major handle. `add(&x, &x)` and `matmul(&sum, &y)` return new handles using the
same f64 kernels as MNG2. Only `download(&product)` copies values back. `release(&sum)`
invalidates every clone; dropping a handle alone does not release it. `close()` frees
all remaining storage. Local shape/ownership errors are recoverable; worker or wire
errors terminate the session with `E_CUDA`. The MNG2 timeout setting applies.

MNG3 magic alone returns an empty success. Use MNG2 length/status framing and zero-length
close. Requests are four little-endian u32s `(op, a, b, 0)`: 1 upload (rows, cols,
then f64 bytes), 2 add or 3 matmul (two IDs), 4 download or 5 release (ID, zero),
6 telemetry (zeros). Op 7 uses a 32-byte payload: `(7, left_id, right_id, 0)` followed
by four little-endian u32s `(batches, m, k, n)`. The worker verifies exact flat input
sizes and checks the complete output and cumulative work before launching.
Creation returns a nonzero increasing u32 ID; release returns
empty success. `telemetry()` returns nine little-endian u64s: live, reserved and peak
reserved bytes, allocations, exact-size reuses, H2D and D2H payload bytes, launches,
work. These are worker counters, not profiler measurements or total VRAM.

64 slots maximum; live plus cached storage fits `MN_CUDA_BUDGET_BYTES` (default
24,000,000), evicting free buffers as needed. Context/module overhead is excluded.
Each tensor has 1 to 1,000,000 elements. Cumulative work is limited to 1,000,000
(add: output elements; sum: input elements; matmul: m*k*n per batch). Operations
synchronize individually. No automatic VM/training integration or cross-session sharing.

### Resident BF16 and FP16

`upload_bf16(rows, cols, bits)` and `upload_fp16(rows, cols, bits)` accept raw
`&[u16]` storage (see `mn_core::simd::{quantize_bf16, quantize_fp16}`). Inspect
`handle.dtype()` and use `download_bf16` or `download_fp16` for raw result bits.
`add`, `matmul` and `release` use the same rank-2 handles as f64. Both operands
must have the same dtype. No implicit casts, BF16 × FP16, or dynamic 16-bit shapes.
Add computes in FP32; GEMM accumulates in FP32 via the existing WMMA or optional
cuBLAS path. Both store results at input precision before the next operation.
Op 8 (BF16) and 9 (FP16) are like upload op 1 with two little-endian bytes per
cell. Ops 2–5 infer dtype from the slot. Pool and transfer counters charge actual
bytes. Launches count logical dispatches, not internal cuBLAS kernels or workspace.

### Resident f64 sums and broadcast addition

`sum(&x)` returns a resident 1×1 handle; `sum_axis(&x, 0)` sums down rows and
`sum_axis(&x, 1)` across columns. `sum_dyn(&x, Some(axis))` reduces one zero-based
axis, `None` reduces all. Reduced extents stay at one. Each output sums in logical
order, without a parallel reduction tree. `broadcast_add` and `broadcast_add_dyn`
right-align axes, permitting equal extents or either extent one. Ordinary `add`
and `add_dyn` remain exact-shape. No expanded input buffers or host intermediates.

Op 10 `(10, id, output_rows, 0)` appends three u32s `(outer, width, stride)`
representing a contiguous input reduced across `width`. Op 11 `(11, lhs, rhs, 0)`
appends two four-u32 shapes padded with leading ones. Dynamic outputs remain flat
on the worker. Rebuild both PTX and worker for the new kernels.

```sh
mkdir -p target/resident
nvcc -ptx -arch=compute_89 --fmad=false tools/cuda/strict_f64.cu -o target/resident/mn19.ptx
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I/opt/cuda/include tools/cuda/worker.cpp -ldl -o target/resident/worker
MN_CUDA_WORKER="$PWD/target/resident/worker" cargo test --locked --target-dir target/resident -p mn-core --test n09_resident -- --include-ignored --nocapture
```

### Resident f64 linear backward and AdamW

For rank-2 `Y = X W` with shapes `[m,k] × [k,n]`, `linear_backward(&x, &w, &dy)`
requires `dy` of shape `[m,n]`. It returns two independent handles for
`dX = dY Wᵀ` and `dW = Xᵀ dY`. One kernel reads transposes by index. There is
no implicit averaging, bias gradient, or automatic differentiation. For example,
with the loss `sum(Y²)/2`, use the forward output itself as `dY`:

```rust
for _ in 0..5 {
    let y = session.matmul(&x, &w)?;
    let (dx, dw) = session.linear_backward(&x, &w, &y)?;
    let step = session.adamw_step(&w, &dw, 0.01)?;
    for h in [&y, &dx, &dw] { session.release(h)?; }
}
```

`adamw_step` mutates the weight allocation as observed by **all handle clones**.
The gradient must be a distinct same-shape f64 handle. A weight owns two private
resident moments, initially zero, and its own committed step counter. The worker
computes scalar bias corrections; one GPU kernel computes candidate weights and
moments with β₁=0.9, β₂=0.999, ε=1e-8, decoupled decay 0.01, rate in `(0,1]`.
Only finite results commit. `download_adamw_moments(&w)` explicitly reads both
moments after initialization. Releasing `w` also releases both moments; there is
no cross-session optimizer state or automatic trainer integration.

MNG3 op 12 `(12, x, w, 0)` appends a u32 `dy` ID and returns two u32 IDs.
Op 13 `(13, w, grad, 0)` appends a little-endian f64 rate and returns the u32
committed step. All-zero results for either op signal nonfinite rejection; Rust
returns `E_CUDA` without invalidating the session. Op 14 `(14, w, which, 0)`
downloads first (1) or second (2) moment. All three require the updated worker.

Work charges are `2*m*k*n` for backward and one unit per updated parameter for
AdamW, including rejected numerical attempts. Each launch reads a four-byte
GPU status flag, not a tensor. Transfer counters count tensor payloads only.
The flag uses one pooled eight-byte slot; backward also needs two output slots.
An update needs three candidate slots alongside live weights, gradient and any
previous moments. All count toward the same 64 slots and byte limit, including
peak scratch. Worker resource errors remain terminal. These are synchronized
f64 primitives, not mixed-precision or fused end-to-end training.

```sh
mkdir -p target/resident-opt
nvcc -ptx -arch=compute_89 --fmad=false tools/cuda/strict_f64.cu -o target/resident-opt/mn19.ptx
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I/opt/cuda/include tools/cuda/worker.cpp -ldl -o target/resident-opt/worker
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I/opt/cuda/include -DMN_USE_CUBLAS tools/cuda/worker.cpp -L/opt/cuda/targets/x86_64-linux/lib -lcublas -ldl -o target/resident-opt/blas
MN_CUDA_WORKER="$PWD/target/resident-opt/worker" cargo test --locked --target-dir target/resident-opt -p mn-core --test n09_resident -- --include-ignored --nocapture
LD_LIBRARY_PATH=/opt/cuda/targets/x86_64-linux/lib MN_CUDA_WORKER="$PWD/target/resident-opt/blas" cargo test --locked --target-dir target/resident-opt -p mn-core --test n09_resident -- --include-ignored --nocapture
```

### Explicit f64 TensorDyn handles

`upload_dyn(&Arg::TensorDyn { shape, data })` accepts dense row-major values.
For a view, `upload_dyn_strided(shape, strides, offset, backing)` checks the
reachable indices and packs logical row-major values on the host before one upload.
Strides and offset are nonnegative element counts, not bytes. For example, a dense
2×3 matrix transposed without copying has shape `&[3, 2]` and strides `&[1, 3]`.
Rank must be 1 through 4, with positive extents and at most 1,000,000 elements.
Zero-sized tensors and invalid views fail locally without consuming a device slot.

MNG3 stores these tensors as `1 × numel`. `reshape_dyn(&x, &[1, 3, 2])` preserves
logical order and element count, changing only Rust metadata. `release_dyn(&x)`
invalidates all aliases, including reshapes. `add_dyn(&a, &b)` requires identical
logical shapes (no broadcasting), runs the existing f64 add kernel, and returns
independent storage. `download_dyn(&result)` returns a dense `Arg::TensorDyn`.
`matmul_dyn(&a, &b)` uses the current logical shapes, including metadata-only
reshapes. It maps `[..., m, k] × [..., k, n]` to `[..., m, n]` at ranks 2–4.
Leading dimensions must match exactly, not just in product. No broadcasting.
Rank 2 uses one batch; ranks 3 and 4 flatten the leading axes in row-major order.
The worker allocates one flat result and runs the existing synchronized f64 kernel
once per contiguous batch at checked device offsets. Telemetry adds `batches`
launches and `batches*m*k*n` work, with no H2D or D2H tensor traffic. The result
can feed another resident operation before download. Many small batches incur
per-launch synchronization and are subject to the same request timeout.

This explicit API does not enable automatic TensorDyn dispatch in MNVM.

## Optional cuBLAS worker (Linux, CUDA 13.5, SM 89)

```sh
mkdir -p target/stage-d
nvcc -ptx -arch=compute_89 --fmad=false tools/cuda/strict_f64.cu -o target/stage-d/mn19.ptx
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I/opt/cuda/include -DMN_USE_CUBLAS tools/cuda/worker.cpp -L/opt/cuda/targets/x86_64-linux/lib -lcublas -ldl -o target/stage-d/blas
export LD_LIBRARY_PATH=/opt/cuda/targets/x86_64-linux/lib MN_CUDA_WORKER="$PWD/target/stage-d/blas"
cargo test --locked -p mn-core --test n09 --test cuda_session -- --include-ignored
cargo test --locked -p mn-train nano::tests -- --include-ignored
```

The flag replaces only BF16/FP16 matmul with cublasGemmEx on the session stream,
FP32 accumulation and input-precision output. No retry on WMMA or CPU. Vendor
workspace is outside the tensor payload budget. Tensor Core use is not profiled.
Nano reuses a session within each sequence for up to floor(1000000/(264 H))
head calls. Each op still transfers inputs and results. GRU, BPTT and AdamW
remain CPU operations. The separate linear SGD test supplies X and its transpose.

## Stage P: MNG4 resident Nano training (Linux SM 89)

Build the matching pair together; older workers cannot run this protocol.

```sh
mkdir -p target/p-final
nvcc -ptx -arch=compute_89 --fmad=false tools/cuda/strict_f64.cu -o target/p-final/mn19.ptx
g++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -I/opt/cuda/include tools/cuda/worker.cpp -ldl -o target/p-final/worker
export MN_CUDA_WORKER="$PWD/target/p-final/worker"
cargo test --locked -p mn-train cuda_full -- --ignored
cargo build --locked --release -p mn-train
MN_NANO_TELEMETRY=1 target/release/mn-train nano-train data/tiny_test.txt target/p-final/example.mn --backend cuda-full --size smoke --steps 6 --accum 2 --clip 0.01
```

Use a fresh output path. The host runs the document loop and computes Adam bias corrections. One MNG3 handshake switches to MNG4. Upload six master blocks (embedding, input, recurrent, bias, head, head bias), then first and second moments in the same order. Op 13 initializes compute copies and accumulators. Forward ops 8–12 feed VJPs 3–7. Op 14 accumulates six gradients and invalidates transient IDs while retaining reusable allocations. Op 15 averages, clips, checks all AdamW candidates then commits them. A failed transaction terminates the worker; host state is published only after final downloads and clean close. Restart from the last checkpoint, no automatic retry or device switch.

Op 16 counts H2D/D2H tensor payload bytes and copies (includes index vectors, loss and norm, excludes status flags, protocol and kernel arguments), kernel launches, explicit context barriers, peak arena reservation and exact-size reuse. These are not profiler counters. Default training uses FP32 arithmetic with nearest-even BF16-rounded FP32 compute copies. The separate `cuda` head backend is unchanged. Maximum 80 slots, 1024 predictions/document, 192 MiB by default and 2 billion cumulative work units per invocation. No `--window` on cuda-full.

### Optional mixed forward

Set `MN_NANO_PRECISION=bf16` or `fp16` for `--backend cuda-full` in training, resume and evaluation. Keep the same setting across runs: MNMF stores FP32 state, not the execution mode. Default `fp32` is the reference mode for Rust tests. Mixed GRU and head projections round both operands in WMMA tiles, accumulating in FP32. Nonlinearities, approximate straight-through backward, clipping and AdamW remain FP32. No FP16 gradients or dynamic loss scaling. Overflow rejects the run, never retries on CPU. Use `MN_CUDA_BUDGET_BYTES=536870912` for the 11.56M fixture: budgets over 192 MiB require a driver free-memory check with 1 GiB additional headroom; 512 MiB maximum. The work limit still applies, including to evaluation.

```sh
scripts/release/stage-p-mixed.sh
MN_NANO_PRECISION=bf16 scripts/release/stage-p-benchmark.sh
MN_NANO_PRECISION=fp16 scripts/release/stage-p-benchmark.sh
export MN_CUDA_BUDGET_BYTES=536870912 MN_NANO_PRECISION=bf16 MN_NANO_TELEMETRY=1
target/release/mn-train nano-train data/tiny_test.txt target/p-final/large-a.mn --size nano --steps 1 --backend cuda-full
target/release/mn-train nano-resume target/p-final/large-a.mn target/p-final/large-b.mn data/tiny_test.txt --steps 1 --backend cuda-full
ncu --target-processes all --metrics sm__inst_executed_pipe_tensor.sum --launch-count 1 --kernel-name regex:mn_nano_gemm_bf16 target/release/mn-train nano-eval target/p-final/large-b.mn data/tiny_test.txt --backend cuda-full
```

The last command requires authorized counter access. Static HMMA instructions alone do not establish utilization. Always rebuild the worker and PTX together; do not use historical binaries under tools/cuda.
