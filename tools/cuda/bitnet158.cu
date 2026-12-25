// Mongolia v1.0 BitNet 1.58-bit Ternary {-1, 0, +1} CUDA GEMV/GEMM Kernel
// Supports 2-bit-per-trit (4 trits/byte) AND base-3 5-trit/byte (1.60 bits/weight) packing.

#include <cuda_runtime.h>
#include <stdint.h>

// 4-trits/byte layout: lane in {0, 1, 2} mapped to {-1, 0, +1}.
extern "C" __global__ void mn_bitnet158_4trit_gemv(
    const uint8_t* __restrict__ packed,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    int row_bytes = (cols + 3) / 4;
    const uint8_t* rp = packed + (int64_t)r * row_bytes;
    float acc = 0.0f;
    for (int c = 0; c < cols; ++c) {
        uint8_t byte = rp[c >> 2];
        int code = (int)((byte >> ((c & 3) * 2)) & 3u) - 1;
        // Branchless add/sub accumulation without floating-point multiply!
        if (code == 1) acc += x[c];
        else if (code == -1) acc -= x[c];
    }
    y[r] = acc * scales[r];
}

// Base-3 5-trits/byte layout: byte = sum_{k=0..4} (t_k + 1) * 3^k in [0, 242].
extern "C" __global__ void mn_bitnet158_5trit_gemv(
    const uint8_t* __restrict__ packed,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    int row_bytes = (cols + 4) / 5;
    const uint8_t* rp = packed + (int64_t)r * row_bytes;
    float acc = 0.0f;
    int c = 0;
    for (int bi = 0; bi < row_bytes && c < cols; ++bi) {
        uint32_t v = rp[bi];
        for (int k = 0; k < 5 && c < cols; ++k, ++c) {
            int t = (int)(v % 3u) - 1;
            v /= 3u;
            if (t == 1) acc += x[c];
            else if (t == -1) acc -= x[c];
        }
    }
    y[r] = acc * scales[r];
}
