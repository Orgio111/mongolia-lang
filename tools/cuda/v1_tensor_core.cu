// Mongolia v1.0 CUDA Tensor Core Kernels (BF16 / FP16 / TF32 MMA + Fused Epilogues)
// Target: sm_80+ (Ampere / Ada / Hopper). Compiled via nvcc when CUDA Toolkit is installed.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>
#include <math.h>

using namespace nvcuda;

enum EpilogueMode : int {
    EPILOGUE_NONE = 0,
    EPILOGUE_BIAS = 1,
    EPILOGUE_BIAS_SILU = 2,
    EPILOGUE_BIAS_GELU = 3,
    EPILOGUE_BIAS_RESIDUAL = 4,
};

__device__ __forceinline__ float mn_apply_epilogue(
    float val, int col, const float* bias, const float* residual, int idx, int mode
) {
    if (mode == EPILOGUE_NONE) return val;
    float v = val + (bias ? bias[col] : 0.0f);
    if (mode == EPILOGUE_BIAS) return v;
    if (mode == EPILOGUE_BIAS_SILU) {
        return v / (1.0f + expf(-v));
    }
    if (mode == EPILOGUE_BIAS_GELU) {
        const float k = 0.7978845608f;
        return 0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * v * v * v)));
    }
    if (mode == EPILOGUE_BIAS_RESIDUAL) {
        return v + (residual ? residual[idx] : 0.0f);
    }
    return v;
}

// 2-stage shared-memory tiled BF16 WMMA (16x16x16) with +8 bank-conflict padding.
extern "C" __global__ void mn_wmma_bf16_gemm(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ C,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    int M, int N, int K, int epilogue
) {
#if __CUDA_ARCH__ >= 800
    const int warpM = (blockIdx.y * blockDim.y + threadIdx.y);
    const int warpN = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    const int row = warpM * 16;
    const int col = warpN * 16;
    if (row >= M || col >= N) return;

    __shared__ __nv_bfloat16 smA[16][16 + 8];
    __shared__ __nv_bfloat16 smB[16][16 + 8];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int lane = threadIdx.x % warpSize;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = lane; i < 256; i += 32) {
            int r = i / 16, c = i % 16;
            smA[r][c] = (row + r < M && k0 + c < K) ? A[(row + r) * K + (k0 + c)] : __float2bfloat16(0.0f);
            smB[r][c] = (k0 + r < K && col + c < N) ? B[(k0 + r) * N + (col + c)] : __float2bfloat16(0.0f);
        }
        __syncwarp();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fragA;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fragB;
        wmma::load_matrix_sync(fragA, &smA[0][0], 24);
        wmma::load_matrix_sync(fragB, &smB[0][0], 24);
        wmma::mma_sync(acc, fragA, fragB, acc);
        __syncwarp();
    }

    __shared__ float smC[16][16 + 4];
    wmma::store_matrix_sync(&smC[0][0], acc, 20, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < 256; i += 32) {
        int r = i / 16, c = i % 16;
        if (row + r < M && col + c < N) {
            int idx = (row + r) * N + (col + c);
            C[idx] = mn_apply_epilogue(smC[r][c], col + c, bias, residual, idx, epilogue);
        }
    }
#else
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < M && c < N) {
        float sum = 0.0f;
        for (int p = 0; p < K; ++p) {
            sum += __bfloat162float(A[r * K + p]) * __bfloat162float(B[p * N + c]);
        }
        int idx = r * N + c;
        C[idx] = mn_apply_epilogue(sum, c, bias, residual, idx, epilogue);
    }
#endif
}

// Fused AdamW with explicit weight-decay exclusion mask.
extern "C" __global__ void mn_fused_adamw_step(
    float* __restrict__ w,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    const uint8_t* __restrict__ wd_mask,
    int64_t n,
    float lr, float beta1, float beta2, float eps, float wd,
    float inv_bc1, float inv_bc2
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float grad = g[i];
    float mi = beta1 * m[i] + (1.0f - beta1) * grad;
    float vi = beta2 * v[i] + (1.0f - beta2) * grad * grad;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi * inv_bc1;
    float v_hat = vi * inv_bc2;
    float wi = w[i];
    if (wd_mask[i]) {
        wi *= (1.0f - lr * wd);
    }
    w[i] = wi - lr * m_hat / (sqrtf(v_hat) + eps);
}
