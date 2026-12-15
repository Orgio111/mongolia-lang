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
