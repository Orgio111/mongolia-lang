// Phase 19 candidate kernel ABI. Host contract: nonempty contiguous buffers,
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
