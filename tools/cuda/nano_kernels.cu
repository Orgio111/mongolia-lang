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
