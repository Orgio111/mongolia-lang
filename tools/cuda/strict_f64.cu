// FP32 reverse operations. Each gradient cell has a single writer. Ordered
// reverse-time sums match the host reference even for repeated token IDs.
extern "C" __global__ void mn_ce_vjp(unsigned steps, unsigned classes, const float *logits,
    const unsigned char *targets, float *out) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= steps) return;
    const float *row = logits + t * classes;
    float mx = row[0];
    for (unsigned j = 1; j < classes; ++j) mx = fmaxf(mx, row[j]);
    float sum = 0;
    for (unsigned j = 0; j < classes; ++j) {
        const float v = expf(row[j] - mx);
        out[t * classes + j] = v;
        sum += v;
    }
    for (unsigned j = 0; j < classes; ++j) {
        float &v = out[t * classes + j];
        v = (v / sum - float(j == targets[t])) / float(steps);
    }
}

// y = x W^T + b
extern "C" __global__ void mn_affine_vjp(unsigned steps, unsigned h, unsigned classes,
    const float *x, const float *w, const float *dy, float *dx, float *dw, float *db) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < steps * h) {
        float v = 0;
        for (unsigned j = 0; j < classes; ++j) v += w[j*h+i%h] * dy[(i/h)*classes+j];
        dx[i] = v;
    }
    if (i < classes * h) {
        float v = 0;
        for (unsigned t = steps; t-- > 0;) v += dy[t*classes+i/h] * x[t*h+i%h];
        dw[i] = v;
    }
    if (i < classes) {
        float v = 0;
        for (unsigned t = steps; t-- > 0;) v += dy[t*classes+i];
        db[i] = v;
    }
}

// GRU with reset before the candidate projection. The stream orders these
// three phases for each reverse step. pre stores [T,3H] in z,r,n order.
extern "C" __global__ void mn_gru_gates(unsigned t, unsigned steps, unsigned h,
    const float *hs, const float *z, const float *n, const float *df, float *dh, float *pre) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= h) return;
    const unsigned i = t*h+j;
    const float prev = t ? hs[i-h] : 0.f;
    const float d = df[i] + (t+1 == steps ? 0.f : dh[j]);
    pre[t*3*h+j] = d * (prev-n[i]) * z[i] * (1.f-z[i]);
    pre[t*3*h+2*h+j] = d * (1.f-z[i]) * (1.f-n[i]*n[i]);
    dh[j] = z[i] * d;
}

extern "C" __global__ void mn_gru_reset(unsigned t, unsigned h, const float *hs,
    const float *r, const float *wh, float *dh, float *pre) {
    const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= h) return;
    float s = 0;
    for (unsigned j = 0; j < h; ++j) s += wh[(2*h+j)*h+k] * pre[t*3*h+2*h+j];
    const float prev = t ? hs[(t-1)*h+k] : 0.f;
    const float gate = r[t*h+k];
    pre[t*3*h+h+k] = prev * s * gate * (1.f-gate);
    dh[k] += gate * s;
}

extern "C" __global__ void mn_gru_carry(unsigned t, unsigned h, const float *wh,
    const float *pre, float *dh) {
    const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= h) return;
    float d = dh[k];
    for (unsigned j = 0; j < h; ++j)
        d += wh[j*h+k] * pre[t*3*h+j] + wh[(h+j)*h+k] * pre[t*3*h+h+j];
    dh[k] = d;
}

extern "C" __global__ void mn_gru_inputs(unsigned steps, unsigned e, unsigned h,
    const float *wi, const float *pre, float *dx) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= steps*e) return;
    const float *p = pre + (i/e)*3*h;
    const unsigned k = i%e;
    float v = 0;
    for (unsigned j = 0; j < h; ++j)
        v += wi[j*e+k]*p[j] + wi[(h+j)*e+k]*p[h+j] + wi[(2*h+j)*e+k]*p[2*h+j];
    dx[i] = v;
}

extern "C" __global__ void mn_gru_params(unsigned steps, unsigned e, unsigned h,
    const float *x, const float *hs, const float *r, const float *pre,
    float *dwi, float *dwh, float *db) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 3*h*e) {
        float s = 0;
        for (unsigned t = steps; t-- > 0;) s += pre[t*3*h+i/e] * x[t*e+i%e];
        dwi[i] = s;
    }
    if (i < 3*h*h) {
        float s = 0;
        for (unsigned t = steps; t-- > 0;) {
            float prev = t ? hs[(t-1)*h+i%h] : 0.f;
            if (i/h >= 2*h) prev *= r[t*h+i%h];
            s += pre[t*3*h+i/h] * prev;
        }
        dwh[i] = s;
    }
    if (i < 3*h) {
        float s = 0;
        for (unsigned t = steps; t-- > 0;) s += pre[t*3*h+i];
        db[i] = s;
    }
}

extern "C" __global__ void mn_row_sums(unsigned steps, unsigned h, const float *df, float *sums) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= steps) return;
    float s = 0;
    for (unsigned j = 0; j < h; ++j) s += df[t*h+j];
    sums[t] = s;
}

// Only completed means contribute. The last target-only byte never completes
// a patch at any prediction step, so the result needs just T entries.
extern "C" __global__ void mn_patch_vjp(unsigned steps, unsigned width, float decay,
    const float *sums, float *out) {
    if (blockIdx.x || threadIdx.x) return;
    for (unsigned i = 0; i < steps; ++i) out[i] = 0.f;
    for (unsigned t = steps; t-- > 0;) {
        float weight = 1.f;
        for (unsigned p = (t+1)/width; p-- > 0;) {
            out[p*width] += sums[t] * weight;
            weight *= decay;
        }
    }
    for (unsigned i = 0; i < steps; i += width) {
        const float v = out[i] / float(width);
        for (unsigned j = i; j < steps && j < i+width; ++j) out[j] = v;
    }
}

// Scatter two paths in reference order. One lane owns each feature column.
extern "C" __global__ void mn_embedding_vjp(unsigned steps, unsigned e, unsigned rows,
    const unsigned char *ids, const float *dx, const float *extra, float *out) {
    const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= e) return;
    for (unsigned j = 0; j < rows; ++j) out[j*e+k] = 0.f;
    for (unsigned t = steps; t-- > 0;) out[ids[t]*e+k] += dx[t*e+k];
    if (k == 0) for (unsigned t = 0; t < steps; ++t) out[ids[t]*e] += extra[t];
}

// Phase 19+ candidate kernel ABI. Host contract: nonempty contiguous buffers,
// checked dimensions and distinct output. Compile without contraction or fast math.
extern "C" __global__ void mn19_element(unsigned op, unsigned count,
    const double *lhs, const double *rhs, double *out) {
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    switch (op) {
        case 1: out[i] = lhs[i] + rhs[i]; break;
        case 2: out[i] = lhs[i] - rhs[i]; break;
        case 3: out[i] = lhs[i] * rhs[i]; break;
        case 4: out[i] = lhs[i] / rhs[i]; break;
    }
}

extern "C" __global__ void mn19_matmul(unsigned rows, unsigned inner, unsigned cols,
    const double *lhs, const double *rhs, double *out) {
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)rows * cols) return;
    const unsigned long long row = i / cols;
    const unsigned long long col = i % cols;
    double sum = 0.0;
    for (unsigned k = 0; k < inner; ++k)
        sum += lhs[row * inner + k] * rhs[(unsigned long long)k * cols + col];
    out[i] = sum;
}

extern "C" __global__ void mn19_sum(unsigned count, const double *input, double *out) {
    if (blockIdx.x || threadIdx.x) return;
    double sum = 0.0;
    for (unsigned i = 0; i < count; ++i) sum += input[i];
    *out = sum;
}

// Y = X W. Read both transposes by index, without materializing either one.
extern "C" __global__ void mn19_linear_backward(unsigned m, unsigned k, unsigned n,
    const double *x, const double *w, const double *dy, double *dx, double *dw, unsigned *bad) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m * k) {
        double sum = 0.0;
        for (unsigned j = 0; j < n; ++j)
            sum += dy[(i / k) * n + j] * w[(i % k) * n + j];
        if (!isfinite(sum)) atomicExch(bad, 1u);
        dx[i] = sum;
    }
    if (i < k * n) {
        double sum = 0.0;
        for (unsigned j = 0; j < m; ++j)
            sum += x[j * k + i / n] * dy[j * n + i % n];
        if (!isfinite(sum)) atomicExch(bad, 1u);
        dw[i] = sum;
    }
}

// Never write through the old state: a single invalid lane rejects the whole step.
extern "C" __global__ void mn19_adamw(unsigned count, double rate, double c1, double c2,
    const double *weights, const double *grad, const double *first, const double *second,
    double *next_w, double *next_m, double *next_v, unsigned *bad) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const double g = grad[i];
    const double m = 0.9 * (first ? first[i] : 0.0) + (1.0 - 0.9) * g;
    const double v = 0.999 * (second ? second[i] : 0.0) + (1.0 - 0.999) * (g * g);
    const double mh = m / c1, vh = v / c2;
    const double w = weights[i] * (1.0 - rate * 0.01) - rate * (mh / (sqrt(vh) + 1e-8));
    if (!isfinite(mh) || !isfinite(vh) || vh < 0.0 || !isfinite(w)) {
        atomicExch(bad, 1u);
        return;
    }
    next_w[i] = w;
    next_m[i] = m;
    next_v[i] = v;
}

// One thread per output; preserve left-to-right summation within each slice.
extern "C" __global__ void mn19_sum_axis(unsigned count, unsigned width, unsigned stride,
    const double *input, double *out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned start = (i / stride) * width * stride + i % stride;
    double sum = 0.0;
    for (unsigned j = 0; j < width; ++j) sum += input[start + j * stride];
    out[i] = sum;
}

// Four right-aligned extents per operand; singleton dimensions reuse index zero.
struct BroadcastShape { unsigned dims[4]; };
extern "C" __global__ void mn19_broadcast_add(unsigned count, BroadcastShape a, BroadcastShape b,
    const double *lhs, const double *rhs, double *out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned rem = i, x = 0, y = 0, sx = 1, sy = 1;
    for (int axis = 3; axis >= 0; --axis) {
        const unsigned m = a.dims[axis], n = b.dims[axis];
        const unsigned dim = m > n ? m : n;
        const unsigned coord = rem % dim;
        rem /= dim;
        if (m != 1) x += coord * sx;
        if (n != 1) y += coord * sy;
        sx *= m;
        sy *= n;
    }
    out[i] = lhs[x] + rhs[y];
}

// ====================================================================
// BF16 / FP16 Tensor-Core kernels for SM 89 (Ada Lovelace)
// ====================================================================
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

// BF16 Elementwise (op=1:add, 2:sub, 3:mul, 4:div)
extern "C" __global__ void mn19_element_bf16(unsigned op, unsigned count,
    const __nv_bfloat16 *lhs, const __nv_bfloat16 *rhs, __nv_bfloat16 *out) {
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float a = __bfloat162float(lhs[i]);
    float b = __bfloat162float(rhs[i]);
    float result = 0.0f;
    switch (op) {
        case 1: result = a + b; break;
        case 2: result = a - b; break;
        case 3: result = a * b; break;
        case 4: result = a / b; break;
    }
    out[i] = __float2bfloat16_rn(result);
}

// FP16 Elementwise (op=1:add, 2:sub, 3:mul, 4:div)
extern "C" __global__ void mn19_element_fp16(unsigned op, unsigned count,
    const half *lhs, const half *rhs, half *out) {
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float a = __half2float(lhs[i]);
    float b = __half2float(rhs[i]);
    float result = 0.0f;
    switch (op) {
        case 1: result = a + b; break;
        case 2: result = a - b; break;
        case 3: result = a * b; break;
        case 4: result = a / b; break;
    }
    out[i] = __float2half_rn(result);
}

// BF16 Tensor-Core Matmul (WMMA 16x16x16) via padded shared tiles + load_matrix_sync.
extern "C" __global__ void mn19_matmul_bf16(unsigned rows, unsigned inner, unsigned cols,
    const __nv_bfloat16 *lhs, const __nv_bfloat16 *rhs, __nv_bfloat16 *out) {
    constexpr unsigned WMMA_M = 16;
    constexpr unsigned WMMA_N = 16;
    constexpr unsigned WMMA_K = 16;
    const unsigned warp_id = threadIdx.y;
    const unsigned tile_m = (blockIdx.y * 8 + warp_id) * WMMA_M;
    const unsigned tile_n = blockIdx.x * WMMA_N;
    if (tile_m >= rows || tile_n >= cols) return;
    __shared__ __nv_bfloat16 a_tile[8][WMMA_M][WMMA_K];
    __shared__ __nv_bfloat16 b_tile[8][WMMA_K][WMMA_N];
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);
    const unsigned lane = (threadIdx.y * 32u + threadIdx.x) % 32u;
    (void)lane;
    // Cooperative fill: 256 threads fill 256 elems each tile.
    const unsigned tid = threadIdx.x; // lane-local, stride-filled below
    for (unsigned k_base = 0; k_base < inner; k_base += WMMA_K) {
        for (unsigned t = tid; t < WMMA_M * WMMA_K; t += 32u) {
            unsigned i = t / WMMA_K, kk = t % WMMA_K;
            unsigned row = tile_m + i, k_idx = k_base + kk;
            a_tile[warp_id][i][kk] = (row < rows && k_idx < inner) ? lhs[row * inner + k_idx] : __float2bfloat16_rn(0.0f);
        }
        for (unsigned t = tid; t < WMMA_K * WMMA_N; t += 32u) {
            unsigned kk = t / WMMA_N, j = t % WMMA_N;
            unsigned k_idx = k_base + kk, col = tile_n + j;
            b_tile[warp_id][kk][j] = (k_idx < inner && col < cols) ? rhs[k_idx * cols + col] : __float2bfloat16_rn(0.0f);
        }
        __syncthreads();
        wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __nv_bfloat16, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __nv_bfloat16, wmma::row_major> b_frag;
        wmma::load_matrix_sync(a_frag, &a_tile[warp_id][0][0], WMMA_K);
        wmma::load_matrix_sync(b_frag, &b_tile[warp_id][0][0], WMMA_N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncthreads();
    }
    __shared__ float c_tile[8][WMMA_M][WMMA_N];
    wmma::store_matrix_sync(&c_tile[warp_id][0][0], c_frag, WMMA_N, wmma::mem_row_major);
    __syncthreads();
    for (unsigned t = tid; t < WMMA_M * WMMA_N; t += 32u) {
        unsigned i = t / WMMA_N, j = t % WMMA_N;
        unsigned row = tile_m + i, col = tile_n + j;
        if (row < rows && col < cols) out[row * cols + col] = __float2bfloat16_rn(c_tile[warp_id][i][j]);
    }
}

// FP16 Tensor-Core Matmul (WMMA 16x16x16) via padded shared tiles + load_matrix_sync.
extern "C" __global__ void mn19_matmul_fp16(unsigned rows, unsigned inner, unsigned cols,
    const half *lhs, const half *rhs, half *out) {
    constexpr unsigned WMMA_M = 16;
    constexpr unsigned WMMA_N = 16;
    constexpr unsigned WMMA_K = 16;
    const unsigned warp_id = threadIdx.y;
    const unsigned tile_m = (blockIdx.y * 8 + warp_id) * WMMA_M;
    const unsigned tile_n = blockIdx.x * WMMA_N;
    if (tile_m >= rows || tile_n >= cols) return;
    __shared__ half a_tile[8][WMMA_M][WMMA_K];
    __shared__ half b_tile[8][WMMA_K][WMMA_N];
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);
    const unsigned tid = threadIdx.x; // lane-local, stride-filled below
    for (unsigned k_base = 0; k_base < inner; k_base += WMMA_K) {
        for (unsigned t = tid; t < WMMA_M * WMMA_K; t += 32u) {
            unsigned i = t / WMMA_K, kk = t % WMMA_K;
            unsigned row = tile_m + i, k_idx = k_base + kk;
            a_tile[warp_id][i][kk] = (row < rows && k_idx < inner) ? lhs[row * inner + k_idx] : __float2half_rn(0.0f);
        }
        for (unsigned t = tid; t < WMMA_K * WMMA_N; t += 32u) {
            unsigned kk = t / WMMA_N, j = t % WMMA_N;
            unsigned k_idx = k_base + kk, col = tile_n + j;
            b_tile[warp_id][kk][j] = (k_idx < inner && col < cols) ? rhs[k_idx * cols + col] : __float2half_rn(0.0f);
        }
        __syncthreads();
        wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
        wmma::load_matrix_sync(a_frag, &a_tile[warp_id][0][0], WMMA_K);
        wmma::load_matrix_sync(b_frag, &b_tile[warp_id][0][0], WMMA_N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncthreads();
    }
    __shared__ float c_tile[8][WMMA_M][WMMA_N];
    wmma::store_matrix_sync(&c_tile[warp_id][0][0], c_frag, WMMA_N, wmma::mem_row_major);
    __syncthreads();
    for (unsigned t = tid; t < WMMA_M * WMMA_N; t += 32u) {
        unsigned i = t / WMMA_N, j = t % WMMA_N;
        unsigned row = tile_m + i, col = tile_n + j;
        if (row < rows && col < cols) out[row * cols + col] = __float2half_rn(c_tile[warp_id][i][j]);
    }
}

// BF16 Sum reduction (single-thread for now, can be optimized later)
extern "C" __global__ void mn19_sum_bf16(unsigned count, const __nv_bfloat16 *input, __nv_bfloat16 *out) {
    if (blockIdx.x || threadIdx.x) return;
    float sum = 0.0f;
    for (unsigned i = 0; i < count; ++i) sum += __bfloat162float(input[i]);
    *out = __float2bfloat16_rn(sum);
}

// FP16 Sum reduction
extern "C" __global__ void mn19_sum_fp16(unsigned count, const half *input, half *out) {
    if (blockIdx.x || threadIdx.x) return;
    float sum = 0.0f;
    for (unsigned i = 0; i < count; ++i) sum += __half2float(input[i]);
    *out = __float2half_rn(sum);
}

// F64 Transpose
extern "C" __global__ void mn19_transpose(unsigned rows, unsigned cols, const double *input, double *out) {
    unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < cols && y < rows) {
        out[x * rows + y] = input[y * cols + x];
    }
}

// BF16 Transpose
extern "C" __global__ void mn19_transpose_bf16(unsigned rows, unsigned cols, const __nv_bfloat16 *input, __nv_bfloat16 *out) {
    unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < cols && y < rows) {
        out[x * rows + y] = input[y * cols + x];
    }
}

// FP16 Transpose
extern "C" __global__ void mn19_transpose_fp16(unsigned rows, unsigned cols, const half *input, half *out) {
    unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < cols && y < rows) {
        out[x * rows + y] = input[y * cols + x];
    }
}
// GPU-native forward kernels for NEXUS Nano training.
// Compiled into mn19.ptx via compile_ptx.py together with strict_f64.cu.

extern "C" __global__ void mn19_sigmoid(unsigned count, const double *input, double *out) {
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out[i] = 1.0 / (1.0 + exp(-input[i]));
}

extern "C" __global__ void mn19_tanh(unsigned count, const double *input, double *out) {
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out[i] = tanh(input[i]);
}

extern "C" __global__ void mn19_gather(unsigned rows, unsigned cols, const unsigned char *ids,
    const double *lhs, double *out) {
    const unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (unsigned long long)rows) return;
    const unsigned row = ids[t];
    for (unsigned j = 0; j < cols; ++j)
        out[t * cols + j] = lhs[(unsigned long long)row * cols + j];
}

extern "C" __global__ void mn19_softmax_ce(unsigned steps, unsigned classes,
    const double *logits, const unsigned char *targets, double *loss_out, double *probs) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= steps) return;
    const double *row = logits + (unsigned long long)t * classes;
    double mx = row[0];
    for (unsigned j = 1; j < classes; ++j) if (row[j] > mx) mx = row[j];
    double sum = 0.0;
    for (unsigned j = 0; j < classes; ++j) {
        const double v = exp(row[j] - mx);
        probs[(unsigned long long)t * classes + j] = v;
        sum += v;
    }
    double lse = mx + log(sum);
    double nce = lse - row[(unsigned long long)targets[t]];
    loss_out[t] = nce;
}

// X * W^T. Each warp owns aligned tiles, including the single-row recurrent
// projections. Reset multiplication, bias and all accumulated values are FP32.
template<class T>
__device__ void mn_nano_project(unsigned m, unsigned k, unsigned n, const float *x,
    const float *w, const float *bias, float *out, const float *reset, unsigned *bad) {
    unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    unsigned tile = blockIdx.x * 4 + warp, cols = (n+15)/16;
    unsigned row = tile/cols*16, col = tile%cols*16;
    if (row >= m) return;
    __shared__ __align__(32) T a[4][256], b[4][256];
    __shared__ __align__(32) float c[4][256];
    wmma::fragment<wmma::accumulator,16,16,16,float> sum;
    wmma::fill_fragment(sum,0.0f);
    for (unsigned base = 0; base < k; base += 16) {
        for (unsigned p = lane; p < 256; p += 32) {
            unsigned i = row+p/16, j = col+p/16, d = base+p%16;
            float v = i < m && d < k ? x[i*k+d] : 0.0f;
            if (reset && i < m && d < k) v *= reset[d];
            T lhs(v), rhs(j < n && d < k ? w[j*k+d] : 0.0f);
            if (!isfinite(float(lhs)) || !isfinite(float(rhs))) atomicExch(bad,1u);
            a[warp][p] = lhs;
            b[warp][p] = rhs;
        }
        __syncwarp();
        wmma::fragment<wmma::matrix_a,16,16,16,T,wmma::row_major> af;
        wmma::fragment<wmma::matrix_b,16,16,16,T,wmma::col_major> bf;
        wmma::load_matrix_sync(af,a[warp],16);
        wmma::load_matrix_sync(bf,b[warp],16);
        wmma::mma_sync(sum,af,bf,sum);
        __syncwarp();
    }
    wmma::store_matrix_sync(c[warp],sum,16,wmma::mem_row_major);
    __syncwarp();
    for (unsigned p = lane; p < 256; p += 32) {
        unsigned i = row+p/16, j = col+p%16;
        if (i < m && j < n) {
            float v = c[warp][p] + (bias ? bias[j] : 0.0f);
            if (!isfinite(v)) atomicExch(bad,1u);
            out[i*n+j] = v;
        }
    }
}

extern "C" __global__ void mn_nano_gemm_fp16(unsigned m, unsigned k, unsigned n,
    const float *x, const float *w, const float *bias, float *out, const float *reset, unsigned *bad) {
    mn_nano_project<half>(m,k,n,x,w,bias,out,reset,bad);
}
extern "C" __global__ void mn_nano_gemm_bf16(unsigned m, unsigned k, unsigned n,
    const float *x, const float *w, const float *bias, float *out, const float *reset, unsigned *bad) {
    mn_nano_project<__nv_bfloat16>(m,k,n,x,w,bias,out,reset,bad);
}

extern "C" __global__ void mn_nano_gates(unsigned t, unsigned h, const float *pre,
    const float *rec, float *z, float *r, unsigned *bad) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= 2*h) return;
    float a = pre[t*3*h+j] + (t ? rec[j] : 0.0f);
    if (!isfinite(a)) atomicExch(bad,1u);
    float v = expf(-fabsf(a));
    (j < h ? z : r)[t*h+j%h] = (a < 0 ? v : 1.0f)/(1.0f+v);
}
extern "C" __global__ void mn_nano_state(unsigned t, unsigned h, const float *pre,
    const float *rec, const float *z, float *n, float *hs, unsigned *bad) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= h) return;
    unsigned i = t*h+j;
    float a = pre[(3*t+2)*h+j] + (t ? rec[j] : 0.0f);
    if (!isfinite(a)) atomicExch(bad,1u);
    n[i] = tanhf(a);
    hs[i] = (1.0f-z[i])*n[i] + z[i]*(t ? hs[i-h] : 0.0f);
}

extern "C" __global__ void mn_nano_finite(unsigned count, const float *x, unsigned *bad) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && !isfinite(x[i])) atomicExch(bad,1u);
}

// Preserve legacy BF16-rounded compute copies in default FP32 mode. Neither
// VJPs nor gradient storage narrow to half, so no loss scaling is needed.
__device__ float mn_round_compute(float x, unsigned fp16) {
    if (fp16) return __half2float(__float2half_rn(x));
    unsigned bits = __float_as_uint(x);
    return __uint_as_float((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

extern "C" __global__ void mn_train_init(unsigned count, const float *w, const float *v,
    float *compute, float *acc, unsigned *bad, unsigned fp16) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    compute[i] = mn_round_compute(w[i],fp16);
    acc[i] = 0.0f;
    if (v[i] < 0 || !isfinite(compute[i])) atomicExch(bad, 1u);
}

extern "C" __global__ void mn_train_add(unsigned count, const float *grad, float *acc, unsigned *bad) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    acc[i] += grad[i];
    if (!isfinite(acc[i])) atomicExch(bad, 1u);
}

// Chain the six blocks in flat Nano order, preserving Rust's sequential FP32 sum.
extern "C" __global__ void mn_train_norm(unsigned block, unsigned count, const float *acc,
    float inv, float *norm) {
    if (threadIdx.x) return;
    float sum = block ? *norm : 0.0f;
    for (unsigned i = 0; i < count; ++i) {
        float g = acc[i] * inv;
        sum += g * g;
    }
    *norm = block == 5 ? sqrtf(sum) : sum;
}

// Same strict arithmetic in both passes; no persistent writes in the validation pass.
extern "C" __global__ void mn_train_adam(unsigned count, float *w, float *m, float *v,
    float *compute, float *acc, float inv, float rate, float clip, float c1, float c2,
    const float *norm, unsigned *bad, unsigned commit, unsigned fp16) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float g = acc[i] * inv;
    if (clip > 0 && *norm > clip) g *= clip / *norm;
    const float b1 = 0.9f, b2 = 0.999f;
    float mi = b1*m[i] + (1.0f-b1)*g;
    float vi = b2*v[i] + (1.0f-b2)*g*g;
    float mh = mi/c1, vh = vi/c2;
    float wi = w[i]*(1.0f-rate*0.01f) - rate*mh/(sqrtf(vh)+1e-8f);
    float rounded = mn_round_compute(wi,fp16);
    if (!isfinite(*norm) || !isfinite(mh) || !isfinite(vh) || vh < 0 ||
        !isfinite(wi) || !isfinite(rounded)) {
        atomicExch(bad, 1u);
        return;
    }
    if (commit) {
        w[i] = wi;
        m[i] = mi;
        v[i] = vi;
        compute[i] = rounded;
        acc[i] = 0.0f;
    }
}

// MNG4 FP32 forward. Activations use the same row-major layout as the VJPs.
extern "C" __global__ void mn_embedding_forward(unsigned steps, unsigned e, const float *emb,
    const unsigned char *ids, float *xs) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < steps * e) xs[i] = emb[ids[i / e] * e + i % e];
}

extern "C" __global__ void mn_gru_forward_gates(unsigned t, unsigned e, unsigned h,
    const float *xs, const float *wi, const float *wh, const float *bi, const float *hs,
    float *z, float *r) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= 2*h) return;
    float a = bi[j];
    for (unsigned k = 0; k < e; ++k) a += wi[j*e+k] * xs[t*e+k];
    if (t) for (unsigned k = 0; k < h; ++k) a += wh[j*h+k] * hs[(t-1)*h+k];
    float v = expf(-fabsf(a));
    (j < h ? z : r)[t*h + j%h] = (a < 0 ? v : 1.0f) / (1.0f + v);
}

extern "C" __global__ void mn_gru_forward_state(unsigned t, unsigned e, unsigned h,
    const float *xs, const float *wi, const float *wh, const float *bi, float *hs,
    const float *z, const float *r, float *n) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= h) return;
    unsigned row = 2*h+j, i = t*h+j;
    float a = bi[row];
    for (unsigned k = 0; k < e; ++k) a += wi[row*e+k] * xs[t*e+k];
    if (t) for (unsigned k = 0; k < h; ++k)
        a += wh[row*h+k] * (r[t*h+k] * hs[(t-1)*h+k]);
    n[i] = tanhf(a);
    hs[i] = (1.0f-z[i]) * n[i] + z[i] * (t ? hs[i-h] : 0.0f);
}

extern "C" __global__ void mn_patch_forward(unsigned steps, unsigned h, unsigned e,
    unsigned width, float decay, const float *hs, const float *xs, float *fused) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= steps) return;
    // Include the patch ending at t, newest first to preserve CPU summation order.
    float ctx = 0.0f, weight = 1.0f;
    for (unsigned p = (t+1)/width; p > 0; --p) {
        float sum = 0.0f;
        for (unsigned k = (p-1)*width; k < p*width; ++k) sum += xs[k*e];
        ctx += weight * (sum / width);
        weight *= decay;
    }
    for (unsigned j = 0; j < h; ++j) fused[t*h+j] = hs[t*h+j] + ctx;
}

extern "C" __global__ void mn_affine_forward(unsigned steps, unsigned h, unsigned classes,
    const float *fused, const float *head, const float *hb, float *logits) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= steps * classes) return;
    unsigned c = i % classes, t = i / classes;
    float acc = hb[c];
    for (unsigned j = 0; j < h; ++j) acc += head[c*h+j] * fused[t*h+j];
    logits[i] = acc;
}

// One block, at most 1024 steps. Sum in sequence order like nano.rs.
extern "C" __global__ void mn_ce_forward(unsigned steps, unsigned classes, const float *logits,
    const unsigned char *targets, float *loss) {
    __shared__ float losses[1024];
    for (unsigned t = threadIdx.x; t < steps; t += blockDim.x) {
        const float *row = logits + t*classes;
        float mx = row[0];
        for (unsigned j = 1; j < classes; ++j) mx = fmaxf(mx, row[j]);
        float sum = 0.0f;
        for (unsigned j = 0; j < classes; ++j) sum += expf(row[j] - mx);
        losses[t] = (mx + logf(sum)) - row[targets[t]];
    }
    __syncthreads();
    if (!threadIdx.x) {
        float total = 0.0f;
        for (unsigned t = 0; t < steps; ++t) total += losses[t];
        *loss = total / steps;
    }
}
