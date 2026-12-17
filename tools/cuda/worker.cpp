// Linux x86-64 CUDA Driver ABI worker.
// MNG1 keeps the original one-request wire format. MNG2 keeps one
// context, module, stream and event alive for all requests in one session.
// Buffer pooling: device buffers are cached and reused across operations.
// Data types: F64 (base ops 1-6), BF16 (ops 9-14), FP16 (ops 17-22)
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>
#include <unordered_map>
#include <deque>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#ifdef MN_USE_CUBLAS
#include <cublas_v2.h>
#include <string>
#endif

using DevicePtr = std::uint64_t;
static void *driver;

static constexpr std::size_t MAX_ELEMENTS = 1000000;
static constexpr std::size_t MAX_WORK = 1000000;
static constexpr std::size_t HEADER_BYTES = 16;
static constexpr std::size_t ERROR_MAX_BYTES = 4096;
static constexpr std::size_t REQUEST_MAX_BYTES = HEADER_BYTES + 2 * MAX_ELEMENTS * sizeof(double);
static constexpr std::size_t RESPONSE_MAX_BYTES = 1 + MAX_ELEMENTS * sizeof(double);
static constexpr unsigned STATUS_OK = 0;
static constexpr unsigned STATUS_ERROR = 1;

// Operation codes (extended)
static constexpr unsigned OP_ADD = 1;
static constexpr unsigned OP_SUB = 2;
static constexpr unsigned OP_MUL = 3;
static constexpr unsigned OP_DIV = 4;
static constexpr unsigned OP_MATMUL = 5;
static constexpr unsigned OP_SUM = 6;
static constexpr unsigned OP_TRANSPOSE = 7;
// Extended ops for BF16 (base + 8)
static constexpr unsigned OP_ADD_BF16 = 9;
static constexpr unsigned OP_SUB_BF16 = 10;
static constexpr unsigned OP_MUL_BF16 = 11;
static constexpr unsigned OP_DIV_BF16 = 12;
static constexpr unsigned OP_MATMUL_BF16 = 13;
static constexpr unsigned OP_SUM_BF16 = 14;
// Extended ops for FP16 (base + 16)
static constexpr unsigned OP_ADD_FP16 = 17;
static constexpr unsigned OP_SUB_FP16 = 18;
static constexpr unsigned OP_MUL_FP16 = 19;
static constexpr unsigned OP_DIV_FP16 = 20;
static constexpr unsigned OP_MATMUL_FP16 = 21;
static constexpr unsigned OP_SUM_FP16 = 22;
// Resident f64 activation / elementwise ops (see nano_kernels.cu mn19_sigmoid / mn19_tanh).
// Op 15 is transpose; 30/31 are free and unused by the resident wire protocol.
static constexpr unsigned OP_SIGMOID = 30;
static constexpr unsigned OP_TANH = 31;
static constexpr unsigned OP_ELEM_SUB = 24;
static constexpr unsigned OP_ELEM_MUL = 25;

// Detect data type from opcode
static inline int dtype_from_op(unsigned op) {
    if (op >= 17 && op <= 22) return 2; // FP16
    if (op >= 9 && op <= 14) return 1;  // BF16
    return 0; // F64
}

static inline unsigned base_op(unsigned op) {
    if (op >= 17 && op <= 22) return op - 16;
    if (op >= 9 && op <= 14) return op - 8;
    return op;
}

// Data type tag shared by DeviceSession and ResidentPool. DeviceSession is
// defined before ResidentPool, so Dtype must live at file scope so that
// DeviceSession::run_transpose can reference it.
enum class Dtype { F64, BF16, FP16 };

// The symbol is resolved for every call so the fake driver in check_host can
// stand in for libcuda without a separate worker build.
template<typename... Args>
void call(const char *name, Args... args) {
    auto function = reinterpret_cast<int (*)(Args...)>(dlsym(driver, name));
    if (!function) throw std::runtime_error(name);
    int status = function(args...);
    if (status) {
        std::fprintf(stderr, "%s: CUDA status %d\n", name, status);
        throw std::runtime_error("CUDA operation failed");
    }
}

static void read_exact(void *out, std::size_t size) {
    if (size && std::fread(out, 1, size, stdin) != size)
        throw std::runtime_error("truncated device request");
}

static void write_exact(const void *data, std::size_t size) {
    if (size && std::fwrite(data, 1, size, stdout) != size)
        throw std::runtime_error("output failure");
}

static unsigned le32(const unsigned char *bytes) {
    return static_cast<unsigned>(bytes[0]) |
           static_cast<unsigned>(bytes[1]) << 8 |
           static_cast<unsigned>(bytes[2]) << 16 |
           static_cast<unsigned>(bytes[3]) << 24;
}

static unsigned read_u32() {
    unsigned char bytes[4];
    read_exact(bytes, sizeof bytes);
    return le32(bytes);
}

// A clean EOF ends a session. A short read or a mid-frame EOF is an error.
static bool read_u32_allow_eof(unsigned &value) {
    unsigned char bytes[4];
    const auto amount = std::fread(bytes, 1, sizeof bytes, stdin);
    if (amount == 0) {
        if (std::feof(stdin)) return false;
        throw std::runtime_error("device input failure");
    }
    if (amount != sizeof bytes) throw std::runtime_error("truncated session frame length");
    value = le32(bytes);
    return true;
}

static void write_u32(unsigned value) {
    const unsigned char bytes[4] = {
        static_cast<unsigned char>(value),
        static_cast<unsigned char>(value >> 8),
        static_cast<unsigned char>(value >> 16),
        static_cast<unsigned char>(value >> 24),
    };
    write_exact(bytes, sizeof bytes);
}

static void write_status(unsigned status) {
    const unsigned char byte = static_cast<unsigned char>(status);
    write_exact(&byte, 1);
}

static std::size_t area(unsigned rows, unsigned cols) {
    if (!rows || !cols || rows > MAX_ELEMENTS / cols)
        throw std::runtime_error("invalid tensor extent");
    return std::size_t(rows) * cols;
}

struct Layout {
    std::size_t left;
    std::size_t right;
    std::size_t count;
};

static Layout layout(unsigned op, unsigned m, unsigned k, unsigned n, int dtype = 0) {
    unsigned base = base_op(op);
    if (base < 1 || base > 6 || (base < 5 && n != k) || (base == 6 && n != 1))
        throw std::runtime_error("invalid tensor operation");
    const auto left = area(m, k);
    const auto right = base == 6 ? 0 : base == 5 ? area(k, n) : left;
    const auto count = base == 6 ? 1 : base == 5 ? area(m, n) : left;
    if (base == 5 && count > MAX_WORK / k)
        throw std::runtime_error("matrix work limit");

    std::size_t elem_size = (dtype == 2) ? sizeof(half) : (dtype == 1) ? sizeof(__nv_bfloat16) : sizeof(double);
    const auto request_bytes = HEADER_BYTES + (left + right) * elem_size;
    const auto response_bytes = 1 + count * elem_size;
    if (request_bytes > REQUEST_MAX_BYTES || response_bytes > RESPONSE_MAX_BYTES)
        throw std::runtime_error("device frame exceeds transport bound");
    return {left, right, count};
}

static std::uint64_t setting(const char *key, std::uint64_t fallback) {
    const char *raw = std::getenv(key);
    if (!raw) return fallback;
    std::string_view text(raw);
    std::uint64_t result;
    auto parsed = std::from_chars(raw, raw + text.size(), result);
    if (parsed.ec != std::errc() || parsed.ptr != raw + text.size())
        throw std::runtime_error(key);
    return result;
}

class Driver {
public:
    Driver() {
        driver = dlopen("libcuda.so.1", RTLD_LOCAL | RTLD_NOW);
        if (!driver) throw std::runtime_error("CUDA driver unavailable");
        try {
            call("cuInit", 0u);
        } catch (...) {
            dlclose(std::exchange(driver, nullptr));
            throw;
        }
    }
    ~Driver() noexcept {
        if (driver) dlclose(std::exchange(driver, nullptr));
    }
};

// The context owns all its allocations, modules, streams and events as a region.
class Context {
    void *handle = nullptr;
public:
    explicit Context(int device) { call("cuCtxCreate_v2", &handle, 0u, device); }
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    void close() { if (handle) call("cuCtxDestroy_v2", std::exchange(handle, nullptr)); }
    ~Context() noexcept { try { close(); } catch (...) {} }
};

class Module {
    void *handle = nullptr;
public:
    explicit Module(const std::filesystem::path &path) { call("cuModuleLoad", &handle, path.c_str()); }
    void *handle_value() const { return handle; }
    void close() { if (handle) call("cuModuleUnload", std::exchange(handle, nullptr)); }
    ~Module() noexcept { try { close(); } catch (...) {} }
};


class DeviceBuffer {
    DevicePtr handle = 0;
    std::size_t bytes = 0;
public:
    DeviceBuffer() = default;
    DeviceBuffer(DeviceBuffer&& other) noexcept : handle(std::exchange(other.handle, 0)), bytes(std::exchange(other.bytes, 0)) {}
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            close();
            handle = std::exchange(other.handle, 0);
            bytes = std::exchange(other.bytes, 0);
        }
        return *this;
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void allocate(std::size_t bytes_) {
        if (handle || !bytes_) throw std::runtime_error("invalid device allocation");
        call("cuMemAlloc_v2", &handle, bytes_);
        bytes = bytes_;
    }
    DevicePtr handle_value() const { return handle; }
    std::size_t size() const { return bytes; }
    void close() { if (handle) call("cuMemFree_v2", std::exchange(handle, 0)); bytes = 0; }
    ~DeviceBuffer() noexcept { try { close(); } catch (...) {} }
};

// Session-resident buffers keyed by byte size, reused across operations.
// execute*() acquires up to 3 distinct slots per call (left, right, output);
// slots stay allocated for the session lifetime, freed only on close().
class BufferPool {
    std::unordered_map<std::size_t, std::vector<DeviceBuffer>> pools;
public:
    // slot: 0, 1 or 2. Distinct slots never alias within one operation.
    DeviceBuffer& acquire(std::size_t bytes, unsigned slot) {
        auto &pool = pools[bytes];
        if (pool.capacity() < 3) pool.reserve(3); // references must stay valid across slots
        while (pool.size() <= slot) pool.emplace_back();
        DeviceBuffer &buf = pool[slot];
        if (buf.size() != bytes) buf.allocate(bytes);
        return buf;
    }
    void clear() {
        for (auto &[_, pool] : pools)
            for (auto &buf : pool) buf.close();
        pools.clear();
    }
};

static int device_handle(int ordinal) {
    int device;
    call("cuDeviceGet", &device, ordinal);
    return device;
}

class DeviceSession {
    Driver driver;
    Context context;
    Module module;
    void *stream = nullptr;
    void *event = nullptr;

    // f64 kernels
    void *element_f64 = nullptr;
    void *matmul_f64 = nullptr;
    void *sum_f64 = nullptr;
    void *sum_axis = nullptr;
    void *broadcast_add = nullptr;
    void *transpose_f64 = nullptr;
    void *transpose_bf16 = nullptr;
    void *transpose_fp16 = nullptr;
    void *linear_backward = nullptr;
    void *adamw = nullptr;
    void *sigmoid_f64 = nullptr;
    void *tanh_f64 = nullptr;
    // BF16 kernels
    void *element_bf16 = nullptr;
    void *matmul_bf16 = nullptr;
    void *sum_bf16 = nullptr;
    // FP16 kernels
    void *element_fp16 = nullptr;
    void *matmul_fp16 = nullptr;
    void *sum_fp16 = nullptr;

    // Buffer pool for persistent device memory across operations
    BufferPool buffer_pool;
#ifdef MN_USE_CUBLAS
    cublasHandle_t blas = nullptr;
    static void check_blas(cublasStatus_t status, const char *operation) {
        if (status != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error(std::string(operation) + " status " + std::to_string(status));
    }
#endif

    void mixed_gemm(bool bf16, unsigned m, unsigned k, unsigned n,
                    DevicePtr a, DevicePtr b, DevicePtr c) {
#ifdef MN_USE_CUBLAS
        if (!blas) {
            check_blas(cublasCreate(&blas), "cublasCreate");
            check_blas(cublasSetStream(blas, static_cast<cudaStream_t>(stream)), "cublasSetStream");
        }
        const auto type = bf16 ? CUDA_R_16BF : CUDA_R_16F;
        const float alpha = 1, beta = 0;
        // Row-major C = A B is column-major C^T = B^T A^T, without copies.
        check_blas(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k,
            &alpha, reinterpret_cast<const void*>(b), type, n,
            reinterpret_cast<const void*>(a), type, k,
            &beta, reinterpret_cast<void*>(c), type, n,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "cublasGemmEx");
#else
        void *args[]{&m, &k, &n, &a, &b, &c};
        launch_wmma_kernel(bf16 ? matmul_bf16 : matmul_fp16, args, m, n);
#endif
    }

    // Get or create a buffer of the given byte size
    DeviceBuffer& get_buffer(std::size_t bytes, unsigned slot) {
        return buffer_pool.acquire(bytes, slot);
    }

    void release_all_buffers() {
        buffer_pool.clear();
    }

public:
    explicit DeviceSession(int ordinal, const std::filesystem::path &ptx)
        : driver(), context(device_handle(ordinal)), module(ptx) {
        call("cuStreamCreate", &stream, 1u);
        call("cuEventCreate", &event, 2u);
        call("cuModuleGetFunction", &element_f64, module.handle_value(), "mn19_element");
        call("cuModuleGetFunction", &matmul_f64, module.handle_value(), "mn19_matmul");
        call("cuModuleGetFunction", &sum_f64, module.handle_value(), "mn19_sum");
        call("cuModuleGetFunction", &element_bf16, module.handle_value(), "mn19_element_bf16");
        call("cuModuleGetFunction", &matmul_bf16, module.handle_value(), "mn19_matmul_bf16");
        call("cuModuleGetFunction", &sum_bf16, module.handle_value(), "mn19_sum_bf16");
        call("cuModuleGetFunction", &element_fp16, module.handle_value(), "mn19_element_fp16");
        call("cuModuleGetFunction", &matmul_fp16, module.handle_value(), "mn19_matmul_fp16");
        call("cuModuleGetFunction", &sum_fp16, module.handle_value(), "mn19_sum_fp16");
        call("cuModuleGetFunction", &sigmoid_f64, module.handle_value(), "mn19_sigmoid");
        call("cuModuleGetFunction", &tanh_f64, module.handle_value(), "mn19_tanh");
    }

#ifdef MN_USE_CUBLAS
    ~DeviceSession() noexcept {
        if (blas) cublasDestroy(blas);
    }
#endif
    void close() {
#ifdef MN_USE_CUBLAS
        if (blas) check_blas(cublasDestroy(std::exchange(blas, nullptr)), "cublasDestroy");
#endif
        release_all_buffers();
        module.close();
        context.close();
    }

    // Simple kernel launch (f64): 1 thread per output element
    void launch_simple_kernel(void *kernel, void **args, unsigned grid_x, unsigned block_x) {
        call("cuLaunchKernel", kernel,
             grid_x, 1u, 1u,
             block_x, 1u, 1u, 0u, stream,
             args,
             static_cast<void**>(nullptr));
    }

    // WMMA kernel launch (BF16/FP16): 1 warp per 16x16 tile
    void launch_wmma_kernel(void *kernel, void **args, unsigned m, unsigned n) {
        unsigned grid_x = (n + 15) / 16;
        unsigned grid_y = ((m + 15) / 16 + 7) / 8;
        call("cuLaunchKernel", kernel,
             grid_x, grid_y, 1u,
             32, 8, 1u, 0u, stream,
             args,
             static_cast<void**>(nullptr));
    }

    void execute(unsigned op, unsigned m, unsigned k, unsigned n,
                 const std::vector<double> &a, const std::vector<double> &b,
                 std::vector<double> &result) {
        DeviceBuffer& left = get_buffer(a.size() * sizeof(double), 0);
        DeviceBuffer& right = b.empty() ? left : get_buffer(b.size() * sizeof(double), 1);
        DeviceBuffer& output = get_buffer(result.size() * sizeof(double), 2);

        call("cuMemcpyHtoD_v2", left.handle_value(), static_cast<const void*>(a.data()),
             a.size() * sizeof(double));
        if (!b.empty())
            call("cuMemcpyHtoD_v2", right.handle_value(), static_cast<const void*>(b.data()),
                 b.size() * sizeof(double));
        call("cuCtxSynchronize");

        run_f64(op, m, k, n, left.handle_value(), right.handle_value(), output.handle_value());
        call("cuMemcpyDtoH_v2", static_cast<void*>(result.data()), output.handle_value(),
             result.size() * sizeof(double));
    }

    void run_f64(unsigned op, unsigned m, unsigned k, unsigned n,
                 DevicePtr da, DevicePtr db, DevicePtr out) {
        unsigned length = m * k;
        const unsigned count = op == OP_SUM ? 1 : m * n;
        void *element_args[]{&op, &length, &da, &db, &out};
        void *matrix_args[]{&m, &k, &n, &da, &db, &out};
        void *sum_args[]{&length, &da, &out};
        void *kernel = op == 5 ? matmul_f64 : op == 6 ? sum_f64 : element_f64;

        if (op == 5) {
            // Simple 1-thread-per-output for f64 matmul
            unsigned block_x = 128;
            unsigned grid_x = (static_cast<unsigned>(count) + block_x - 1) / block_x;
            launch_simple_kernel(kernel, matrix_args, grid_x, block_x);
        } else {
            unsigned lanes = op == 6 ? 1 : 128;
            launch_simple_kernel(kernel, op == 6 ? sum_args : element_args,
                                 static_cast<unsigned>((count + lanes - 1) / lanes), lanes);
        }
        call("cuEventRecord", event, stream);
        call("cuEventSynchronize", event);
    }

    void run_mixed(bool bf16, unsigned op, unsigned m, unsigned k, unsigned n,
                   DevicePtr a, DevicePtr b, DevicePtr out) {
        if (op == OP_MATMUL) {
            mixed_gemm(bf16, m, k, n, a, b, out);
        } else {
            unsigned count = m * k;
            void *args[]{&op, &count, &a, &b, &out};
            launch_simple_kernel(bf16 ? element_bf16 : element_fp16, args, (count + 127) / 128, 128);
        }
        call("cuEventRecord", event, stream);
        call("cuEventSynchronize", event);
    }

    // Resolve MNG3-only symbols lazily so older PTX remains usable for MNG1/2.
    void run_reduction(unsigned count, unsigned width, unsigned stride, DevicePtr a, DevicePtr out) {
        if (count == 1) {
            run_f64(OP_SUM, 1, width, 1, a, a, out);
            return;
        }
        if (!sum_axis) call("cuModuleGetFunction", &sum_axis, module.handle_value(), "mn19_sum_axis");
        void *args[]{&count, &width, &stride, &a, &out};
        launch_simple_kernel(sum_axis, args, (count + 127) / 128, 128);
        call("cuEventRecord", event, stream);
        call("cuEventSynchronize", event);
    }

    void run_broadcast(unsigned count, unsigned *dims, DevicePtr a, DevicePtr b, DevicePtr out) {
        if (!broadcast_add)
            call("cuModuleGetFunction", &broadcast_add, module.handle_value(), "mn19_broadcast_add");
        void *args[]{&count, dims, dims + 4, &a, &b, &out};
        launch_simple_kernel(broadcast_add, args, (count + 127) / 128, 128);
        call("cuEventRecord", event, stream);
        call("cuEventSynchronize", event);
    }

    void run_transpose(unsigned rows, unsigned cols, DevicePtr a, DevicePtr out, Dtype dtype) {
        dim3 block(16, 16);
        dim3 grid((cols + 15) / 16, (rows + 15) / 16);
        if (dtype == Dtype::F64) {
            if (!transpose_f64) call("cuModuleGetFunction", &transpose_f64, module.handle_value(), "mn19_transpose");
            void *args[]{&rows, &cols, &a, &out};
            launch_simple_kernel(transpose_f64, args, grid.x * grid.y, 256);
        } else if (dtype == Dtype::BF16) {
            if (!transpose_bf16) call("cuModuleGetFunction", &transpose_bf16, module.handle_value(), "mn19_transpose_bf16");
            void *args[]{&rows, &cols, &a, &out};
            launch_simple_kernel(transpose_bf16, args, grid.x * grid.y, 256);
        } else {
            if (!transpose_fp16) call("cuModuleGetFunction", &transpose_fp16, module.handle_value(), "mn19_transpose_fp16");
            void *args[]{&rows, &cols, &a, &out};
            launch_simple_kernel(transpose_fp16, args, grid.x * grid.y, 256);
        }
        call("cuEventRecord", event, stream);
        call("cuEventSynchronize", event);
    }

    void run_sigmoid(DevicePtr a, DevicePtr out, unsigned count) {
        if (!sigmoid_f64) call("cuModuleGetFunction", &sigmoid_f64, module.handle_value(), "mn19_sigmoid");
        void *args[]{&count, &a, &out};
        launch_simple_kernel(sigmoid_f64, args, (count + 127) / 128, 128);
        call("cuEventRecord", event, stream);
        call("cuEventSynchronize", event);
    }

    void run_tanh(DevicePtr a, DevicePtr out, unsigned count) {
        if (!tanh_f64) call("cuModuleGetFunction", &tanh_f64, module.handle_value(), "mn19_tanh");
        void *args[]{&count, &a, &out};
        launch_simple_kernel(tanh_f64, args, (count + 127) / 128, 128);
        call("cuEventRecord", event, stream);
        call("cuEventSynchronize", event);
    }

    // element_f64 base ops: 1 add, 2 sub, 3 mul, 4 div.
    void run_elem_binary(unsigned base_op, DevicePtr a, DevicePtr b, DevicePtr out, unsigned count) {
        void *args[]{&base_op, &count, &a, &b, &out};
        launch_simple_kernel(element_f64, args, (count + 127) / 128, 128);
        call("cuEventRecord", event, stream);
        call("cuEventSynchronize", event);
    }

    template<typename... Args>
    void vjp_launch(const char *name, unsigned count, Args... params) {
        void *kernel = nullptr;
        call("cuModuleGetFunction", &kernel, module.handle_value(), name);
        void *args[]{&params...};
        launch_simple_kernel(kernel, args, (count + 127) / 128, 128);
    }

    bool checked_launch(void *&kernel, const char *name, unsigned count, void **args, DevicePtr bad) {
        if (!kernel) call("cuModuleGetFunction", &kernel, module.handle_value(), name);
        call("cuMemsetD32Async", bad, 0u, std::size_t(1), stream);
        launch_simple_kernel(kernel, args, (count + 127) / 128, 128);
        call("cuEventRecord", event, stream);
        call("cuEventSynchronize", event);
        unsigned status = 0;
        call("cuMemcpyDtoH_v2", static_cast<void*>(&status), bad, sizeof status);
        return status == 0;
    }

    bool backward(unsigned m, unsigned k, unsigned n, DevicePtr x, DevicePtr w, DevicePtr dy,
                  DevicePtr dx, DevicePtr dw, DevicePtr bad) {
        void *args[]{&m, &k, &n, &x, &w, &dy, &dx, &dw, &bad};
        return checked_launch(linear_backward, "mn19_linear_backward", (m > n ? m : n) * k, args, bad);
    }

    bool update(unsigned count, unsigned step, double rate, DevicePtr w, DevicePtr g,
                DevicePtr m, DevicePtr v, DevicePtr nw, DevicePtr nm, DevicePtr nv, DevicePtr bad) {
        double c1 = 1.0 - std::pow(0.9, step), c2 = 1.0 - std::pow(0.999, step);
        void *args[]{&count, &rate, &c1, &c2, &w, &g, &m, &v, &nw, &nm, &nv, &bad};
        return checked_launch(adamw, "mn19_adamw", count, args, bad);
    }

    void execute_bf16(unsigned op, unsigned m, unsigned k, unsigned n,
                      const std::vector<__nv_bfloat16> &a, const std::vector<__nv_bfloat16> &b,
                      std::vector<__nv_bfloat16> &result) {
        unsigned base_op = (op >= 9 && op <= 14) ? op - 8 : op;
        DeviceBuffer& left = get_buffer(a.size() * sizeof(__nv_bfloat16), 0);
        DeviceBuffer& right = b.empty() ? left : get_buffer(b.size() * sizeof(__nv_bfloat16), 1);
        DeviceBuffer& output = get_buffer(result.size() * sizeof(__nv_bfloat16), 2);

        call("cuMemcpyHtoD_v2", left.handle_value(), static_cast<const void*>(a.data()),
             a.size() * sizeof(__nv_bfloat16));
        if (!b.empty())
            call("cuMemcpyHtoD_v2", right.handle_value(), static_cast<const void*>(b.data()),
                 b.size() * sizeof(__nv_bfloat16));
        call("cuCtxSynchronize");

        DevicePtr da = left.handle_value();
        DevicePtr db = right.handle_value();
        DevicePtr out = output.handle_value();

        unsigned length = static_cast<unsigned>(a.size());
        void *element_args[]{&base_op, &length, &da, &db, &out};
        void *sum_args[]{&length, &da, &out};
        void *kernel = base_op == 6 ? sum_bf16 : element_bf16;

        if (base_op == 5) {
            mixed_gemm(true, m, k, n, da, db, out);
        } else {
            unsigned lanes = base_op == 6 ? 1 : 128;
            launch_simple_kernel(kernel, base_op == 6 ? sum_args : element_args,
                                 static_cast<unsigned>((result.size() + lanes - 1) / lanes), lanes);
        }
        call("cuEventRecord", event, stream);
        call("cuEventSynchronize", event);
        call("cuMemcpyDtoH_v2", static_cast<void*>(result.data()), out,
             result.size() * sizeof(__nv_bfloat16));
    }

    void execute_fp16(unsigned op, unsigned m, unsigned k, unsigned n,
                      const std::vector<half> &a, const std::vector<half> &b,
                      std::vector<half> &result) {
        unsigned base_op = (op >= 17 && op <= 22) ? op - 16 : op;
        DeviceBuffer& left = get_buffer(a.size() * sizeof(half), 0);
        DeviceBuffer& right = b.empty() ? left : get_buffer(b.size() * sizeof(half), 1);
        DeviceBuffer& output = get_buffer(result.size() * sizeof(half), 2);

        call("cuMemcpyHtoD_v2", left.handle_value(), static_cast<const void*>(a.data()),
             a.size() * sizeof(half));
        if (!b.empty())
            call("cuMemcpyHtoD_v2", right.handle_value(), static_cast<const void*>(b.data()),
                 b.size() * sizeof(half));
        call("cuCtxSynchronize");

        DevicePtr da = left.handle_value();
        DevicePtr db = right.handle_value();
        DevicePtr out = output.handle_value();

        unsigned length = static_cast<unsigned>(a.size());
        void *element_args[]{&base_op, &length, &da, &db, &out};
        void *sum_args[]{&length, &da, &out};
        void *kernel = base_op == 6 ? sum_fp16 : element_fp16;

        if (base_op == 5) {
            mixed_gemm(false, m, k, n, da, db, out);
        } else {
            unsigned lanes = base_op == 6 ? 1 : 128;
            launch_simple_kernel(kernel, base_op == 6 ? sum_args : element_args,
                                 static_cast<unsigned>((result.size() + lanes - 1) / lanes), lanes);
        }
        call("cuEventRecord", event, stream);
        call("cuEventSynchronize", event);
        call("cuMemcpyDtoH_v2", static_cast<void*>(result.data()), out,
             result.size() * sizeof(half));
    }
};

static std::filesystem::path ptx_path() {
    return std::filesystem::canonical("/proc/self/exe").parent_path() / "mn19.ptx";
}

template<typename T>
static void write_success_typed(const std::vector<T> &result) {
    const auto bytes = result.size() * sizeof(T);
    if (bytes + 1 > RESPONSE_MAX_BYTES) throw std::runtime_error("response exceeds transport bound");
    write_u32(static_cast<unsigned>(bytes + 1));
    write_status(STATUS_OK);
    write_exact(result.data(), bytes);
    if (std::fflush(stdout)) throw std::runtime_error("output failure");
}

static void write_success(const std::vector<double> &result) {
    write_success_typed(result);
}

// Error responses are deliberately small and framed so a peer can report them
// as E_CUDA rather than silently switching to CPU execution.
static void write_error(std::string_view message) noexcept {
    if (message.size() > ERROR_MAX_BYTES) message = message.substr(0, ERROR_MAX_BYTES);
    try {
        write_u32(static_cast<unsigned>(message.size() + 1));
        write_status(STATUS_ERROR);
        write_exact(message.data(), message.size());
        std::fflush(stdout);
    } catch (...) {}
}

static void check_budget(Layout sizes, std::uint64_t budget, int dtype = 0) {
    std::size_t elem_size = (dtype == 2) ? sizeof(half) : (dtype == 1) ? sizeof(__nv_bfloat16) : sizeof(double);
    const auto bytes = (sizes.left + sizes.right + sizes.count) * elem_size;
    if (bytes > budget)
        throw std::runtime_error("CUDA tensor payload exceeds budget");
}

static int device_ordinal() {
    const auto ordinal = setting("MN_CUDA_DEVICE", 0);
    if (ordinal > std::numeric_limits<int>::max())
        throw std::runtime_error("invalid CUDA device ordinal");
    return static_cast<int>(ordinal);
}

static void execute_mng1() {
    unsigned fields[4];
    read_exact(fields, sizeof fields);
    const auto [op, m, k, n] = fields;
    const auto sizes = layout(op, m, k, n);
    check_budget(sizes, setting("MN_CUDA_BUDGET_BYTES", 24000000));
    std::vector<double> a(sizes.left), b(sizes.right), result(sizes.count);
    read_exact(a.data(), sizes.left * sizeof(double));
    read_exact(b.data(), sizes.right * sizeof(double));
    if (std::getc(stdin) != EOF || std::ferror(stdin))
        throw std::runtime_error("invalid request end");
    DeviceSession session(device_ordinal(), ptx_path());
    session.execute(op, m, k, n, a, b, result);
    session.close();
    write_exact(result.data(), result.size() * sizeof(double));
    if (std::fflush(stdout)) throw std::runtime_error("output failure");
}

// MNG3 is isolated from the legacy scratch pool. Zero denotes a free slot;
// increasing IDs prevent stale handles from aliasing recycled storage.
class ResidentPool {
    static std::size_t bytes_per_cell(Dtype dtype) {
        return dtype == Dtype::F64 ? sizeof(double) : sizeof(std::uint16_t);
    }
    struct Slot {
        Dtype dtype = Dtype::F64;
        DeviceBuffer buffer;
        unsigned id = 0, rows = 0, cols = 0;
        // slots[] never moves. Moment slots are private to their owning weight.
        Slot *first = nullptr, *second = nullptr;
        unsigned step = 0;
        bool internal = false;
        DevicePtr ptr() const { return buffer.handle_value(); }

        DevicePtr batch_ptr(unsigned index, std::size_t cells) const {
            // layout() bounds cells; verify the entire slice before forming its address.
            const auto stride = cells * sizeof(double);
            if (!stride || index >= buffer.size() / stride)
                throw std::runtime_error("resident batch outside allocation");
            const auto offset = index * stride;
            if (offset > std::numeric_limits<DevicePtr>::max() - ptr())
                throw std::runtime_error("resident device offset overflow");
            return ptr() + offset;
        }
    } slots[64];
    unsigned last = 0;
    const std::uint64_t budget = setting("MN_CUDA_BUDGET_BYTES", 24000000);
    std::uint64_t live = 0, reserved = 0, peak = 0, allocations = 0, hits = 0;
    std::uint64_t uploaded = 0, downloaded = 0, launches = 0, work = 0;

    Slot &lookup(unsigned id) {
        for (auto &s : slots) if (id && s.id == id && !s.internal) return s;
        throw std::runtime_error("unknown resident handle");
    }

    void recycle(Slot &s) {
        live -= s.buffer.size();
        s.id = 0;
        s.internal = false;
        s.step = 0;
        s.first = s.second = nullptr;
    }

    Slot &create(unsigned rows, unsigned cols, Dtype dtype = Dtype::F64) {
        const auto bytes = area(rows, cols) * bytes_per_cell(dtype);
        if (last == std::numeric_limits<unsigned>::max() || bytes > budget - live)
            throw std::runtime_error("resident handle or byte budget exhausted");
        Slot *slot = nullptr;
        for (auto &s : slots) {
            if (s.id) continue;
            slot = &s;
            if (s.buffer.size() == bytes) break;
        }
        if (!slot) throw std::runtime_error("resident slot limit");
        if (slot->buffer.size() == bytes) {
            ++hits;
        } else {
            for (auto &s : slots) {
                if (!s.id && (&s == slot || bytes > budget - reserved)) {
                    reserved -= s.buffer.size();
                    s.buffer.close();
                }
            }
            slot->buffer.allocate(bytes);
            reserved += bytes;
            if (reserved > peak) peak = reserved;
            ++allocations;
        }
        live += bytes;
        slot->dtype = dtype;
        slot->rows = rows;
        slot->cols = cols;
        slot->id = ++last;
        return *slot;
    }

public:
    void request(DeviceSession &session, unsigned length) {
        if (length < HEADER_BYTES || length > REQUEST_MAX_BYTES)
            throw std::runtime_error("invalid resident frame");
        unsigned fields[4];
        read_exact(fields, sizeof fields);
        const auto [op, a, b, pad] = fields;
        const bool upload = op == 1 || op == 8 || op == 9;
        const auto expected = HEADER_BYTES + (op == 7 ? 16 : op == 10 ? 12 : op == 11 ? 32 :
                                              op == 12 ? 4 : op == 13 ? 8 : 0);
        if (pad || (!upload && length != expected) || ((op >= 4 && op <= 6) && b) || (op == 6 && a))
            throw std::runtime_error("invalid resident header");
        switch (op) {
        case 1: case 8: case 9: {
            const auto dtype = op == 1 ? Dtype::F64 : op == 8 ? Dtype::BF16 : Dtype::FP16;
            const auto bytes = area(a, b) * bytes_per_cell(dtype);
            if (length != HEADER_BYTES + bytes)
                throw std::runtime_error("resident upload length mismatch");
            auto &out = create(a, b, dtype);
            std::vector<unsigned char> data(bytes);
            read_exact(data.data(), out.buffer.size());
            call("cuMemcpyHtoD_v2", out.ptr(), static_cast<const void*>(data.data()), out.buffer.size());
            call("cuCtxSynchronize");
            uploaded += out.buffer.size();
            write_success_typed(std::vector<unsigned>{out.id});
            break;
        }
        case 2: case 3: {
            auto &x = lookup(a);
            auto &y = lookup(b);
            if (x.dtype != y.dtype) throw std::runtime_error("resident dtype mismatch");
            if (op == 2 ? (x.rows != y.rows || x.cols != y.cols) : x.cols != y.rows)
                throw std::runtime_error("resident shape mismatch");
            const auto kernel = op == 2 ? OP_ADD : OP_MATMUL;
            const auto sizes = layout(kernel, x.rows, x.cols, y.cols);
            const auto cost = sizes.count * (op == 2 ? 1 : x.cols);
            if (cost > MAX_WORK - work) throw std::runtime_error("CUDA session work limit");
            auto &out = create(x.rows, y.cols, x.dtype);
            if (x.dtype == Dtype::F64)
                session.run_f64(kernel, x.rows, x.cols, y.cols, x.ptr(), y.ptr(), out.ptr());
            else
                session.run_mixed(x.dtype == Dtype::BF16, kernel, x.rows, x.cols, y.cols,
                                  x.ptr(), y.ptr(), out.ptr());
            work += cost;
            ++launches;
            write_success_typed(std::vector<unsigned>{out.id});
            break;
        }
        case 4: {
            auto &x = lookup(a);
            std::vector<unsigned char> data(x.buffer.size());
            call("cuMemcpyDtoH_v2", static_cast<void*>(data.data()), x.ptr(), x.buffer.size());
            downloaded += x.buffer.size();
            write_success_typed(data);
            break;
        }
        case 5: {
            auto &x = lookup(a);
            if (x.first) recycle(*x.first);
            if (x.second) recycle(*x.second);
            recycle(x);
            write_success({});
            break;
        }
        case 6:
            write_success_typed(std::vector<std::uint64_t>{live, reserved, peak, allocations, hits,
                                                           uploaded, downloaded, launches, work});
            break;
        case 7: {
            unsigned dims[4];
            read_exact(dims, sizeof dims);
            const auto [batches, m, k, n] = dims;
            const auto sizes = layout(OP_MATMUL, m, k, n);
            auto &x = lookup(a);
            auto &y = lookup(b);
            if (x.dtype != Dtype::F64 || y.dtype != Dtype::F64 ||
                x.rows != 1 || y.rows != 1 || x.cols != area(batches, sizes.left) ||
                y.cols != area(batches, sizes.right))
                throw std::runtime_error("resident matmul storage mismatch");
            const auto count = area(batches, sizes.count);
            if (count > (MAX_WORK - work) / k)
                throw std::runtime_error("CUDA session work limit");
            auto &out = create(1, count);
            for (unsigned i = 0; i < batches; ++i) {
                session.run_f64(OP_MATMUL, m, k, n, x.batch_ptr(i, sizes.left),
                                y.batch_ptr(i, sizes.right), out.batch_ptr(i, sizes.count));
            }
            work += count * k;
            launches += batches;
            write_success_typed(std::vector<unsigned>{out.id});
            break;
        }
        case 10: {
            unsigned dims[3];
            read_exact(dims, sizeof dims);
            const auto [outer, width, stride] = dims;
            auto &x = lookup(a);
            const auto count = area(outer, stride);
            const auto cells = area(count, width);
            if (x.dtype != Dtype::F64 || cells != area(x.rows, x.cols) || !b || count % b)
                throw std::runtime_error("invalid resident reduction");
            if (cells > MAX_WORK - work) throw std::runtime_error("CUDA session work limit");
            auto &out = create(b, count / b);
            session.run_reduction(count, width, stride, x.ptr(), out.ptr());
            work += cells;
            ++launches;
            write_success_typed(std::vector<unsigned>{out.id});
            break;
        }
        case 11: {
            unsigned dims[8];
            read_exact(dims, sizeof dims);
            auto &x = lookup(a);
            auto &y = lookup(b);
            unsigned left = 1, right = 1, count = 1;
            for (unsigned i = 0; i < 4; ++i) {
                const auto m = dims[i], n = dims[i + 4];
                if (m != n && m != 1 && n != 1) throw std::runtime_error("invalid broadcast shape");
                left = area(left, m);
                right = area(right, n);
                count = area(count, m > n ? m : n);
            }
            if (x.dtype != Dtype::F64 || y.dtype != Dtype::F64 ||
                left != area(x.rows, x.cols) || right != area(y.rows, y.cols))
                throw std::runtime_error("invalid broadcast storage");
            if (count > MAX_WORK - work) throw std::runtime_error("CUDA session work limit");
            const unsigned rows = x.rows > y.rows ? x.rows : y.rows;
            if (count % rows) throw std::runtime_error("invalid broadcast output");
            auto &out = create(rows, count / rows);
            session.run_broadcast(count, dims, x.ptr(), y.ptr(), out.ptr());
            work += count;
            ++launches;
            write_success_typed(std::vector<unsigned>{out.id});
            break;
        }
        case 12: {
            auto &x = lookup(a);
            auto &w = lookup(b);
            auto &dy = lookup(read_u32());
            if (x.dtype != Dtype::F64 || w.dtype != Dtype::F64 || dy.dtype != Dtype::F64 ||
                x.cols != w.rows || x.rows != dy.rows || w.cols != dy.cols)
                throw std::runtime_error("invalid linear backward operands");
            const auto cells = area(x.rows, w.cols);
            if (cells > (MAX_WORK - work) / 2 / x.cols)
                throw std::runtime_error("CUDA session work limit");
            auto &dx = create(x.rows, x.cols);
            auto &dw = create(w.rows, w.cols);
            auto &bad = create(1, 1);
            const bool ok = session.backward(x.rows, x.cols, w.cols, x.ptr(), w.ptr(), dy.ptr(),
                                             dx.ptr(), dw.ptr(), bad.ptr());
            work += 2 * cells * x.cols;
            ++launches;
            recycle(bad);
            if (!ok) {
                recycle(dx);
                recycle(dw);
            }
            write_success_typed(std::vector<unsigned>{dx.id, dw.id});
            break;
        }
        case 13: {
            double rate;
            read_exact(&rate, sizeof rate);
            auto &w = lookup(a);
            auto &g = lookup(b);
            if (a == b || w.dtype != Dtype::F64 || g.dtype != Dtype::F64 ||
                w.rows != g.rows || w.cols != g.cols || !(rate > 0 && rate <= 1))
                throw std::runtime_error("invalid AdamW operands or rate");
            const auto count = area(w.rows, w.cols);
            if (count > MAX_WORK - work || w.step >= MAX_WORK)
                throw std::runtime_error("CUDA session work limit");
            auto &nw = create(w.rows, w.cols);
            auto &nm = create(w.rows, w.cols);
            auto &nv = create(w.rows, w.cols);
            auto &bad = create(1, 1);
            const bool ok = session.update(count, w.step + 1, rate, w.ptr(), g.ptr(),
                w.first ? w.first->ptr() : 0, w.second ? w.second->ptr() : 0,
                nw.ptr(), nm.ptr(), nv.ptr(), bad.ptr());
            work += count;
            ++launches;
            recycle(bad);
            if (ok) {
                std::swap(w.buffer, nw.buffer);
                if (w.first) recycle(*w.first);
                if (w.second) recycle(*w.second);
                nm.internal = nv.internal = true;
                w.first = &nm;
                w.second = &nv;
                ++w.step;
            } else {
                recycle(nm);
                recycle(nv);
            }
            recycle(nw);
            write_success_typed(std::vector<unsigned>{ok ? w.step : 0u});
            break;
        }
        case 14: {
            auto &w = lookup(a);
            if (!w.first || (b != 1 && b != 2)) throw std::runtime_error("invalid AdamW moment");
            auto &moment = b == 1 ? *w.first : *w.second;
            std::vector<double> data(area(w.rows, w.cols));
            call("cuMemcpyDtoH_v2", static_cast<void*>(data.data()), moment.ptr(), moment.buffer.size());
            downloaded += moment.buffer.size();
            write_success(data);
            break;
        }
        case 15: {
            auto &x = lookup(a);
            const auto rows = x.rows;
            const auto cols = x.cols;
            const auto cells = area(rows, cols);
            if (cells > MAX_WORK - work) throw std::runtime_error("CUDA session work limit");
            auto &out = create(cols, rows, x.dtype);
            session.run_transpose(rows, cols, x.ptr(), out.ptr(), x.dtype);
            work += cells;
            ++launches;
            write_success_typed(std::vector<unsigned>{out.id});
            break;
        }
        case OP_SIGMOID: {
            auto &x = lookup(a);
            if (x.dtype != Dtype::F64) throw std::runtime_error("sigmoid requires f64");
            const auto cells = area(x.rows, x.cols);
            if (cells > MAX_WORK - work) throw std::runtime_error("CUDA session work limit");
            auto &out = create(x.rows, x.cols, x.dtype);
            session.run_sigmoid(x.ptr(), out.ptr(), cells);
            work += cells;
            ++launches;
            write_success_typed(std::vector<unsigned>{out.id});
            break;
        }
        case OP_TANH: {
            auto &x = lookup(a);
            if (x.dtype != Dtype::F64) throw std::runtime_error("tanh requires f64");
            const auto cells = area(x.rows, x.cols);
            if (cells > MAX_WORK - work) throw std::runtime_error("CUDA session work limit");
            auto &out = create(x.rows, x.cols, x.dtype);
            session.run_tanh(x.ptr(), out.ptr(), cells);
            work += cells;
            ++launches;
            write_success_typed(std::vector<unsigned>{out.id});
            break;
        }
        case 24: case 25: {
            auto &x = lookup(a);
            auto &y = lookup(b);
            if (x.dtype != Dtype::F64 || y.dtype != Dtype::F64) throw std::runtime_error("elementwise op requires f64");
            if (x.rows != y.rows || x.cols != y.cols) throw std::runtime_error("elementwise shape mismatch");
            const auto cells = area(x.rows, x.cols);
            if (cells > MAX_WORK - work) throw std::runtime_error("CUDA session work limit");
            auto &out = create(x.rows, x.cols, x.dtype);
            const unsigned base_op = op == 24 ? 2u : 3u;
            session.run_elem_binary(base_op, x.ptr(), y.ptr(), out.ptr(), cells);
            work += cells;
            ++launches;
            write_success_typed(std::vector<unsigned>{out.id});
            break;
        }
        default: throw std::runtime_error("invalid resident operation");
        }
    }
    void close() { for (auto &s : slots) s.buffer.close(); }
};


// MNG4: standalone FP32 passes or one resident Nano trainer. Only per-document
// slots reset; reserved bytes and cumulative work stay bounded for the session.
// Large configurations that cannot fit the arena are rejected, never offloaded.
class ReverseArena {
    static constexpr unsigned H = 2048, T = 1024, E = 512, C = 1024;
    static constexpr std::size_t max_bytes = 3 * H * H * sizeof(float);
    static std::uint64_t arena_budget() {
        constexpr std::uint64_t base = 192ull << 20, reserve = 1ull << 30;
        auto limit = setting("MN_CUDA_BUDGET_BYTES", base);
        if (!limit || limit > (512ull << 20)) throw std::runtime_error("invalid MNG4 budget (max 512 MiB)");
        if (limit > base) {
            std::size_t available = 0, total = 0;
            call("cuMemGetInfo_v2", &available, &total);
            if (available < limit + reserve) throw std::runtime_error("MNG4 requires 1 GiB free beyond budget");
        }
        return limit;
    }
    enum class Precision { fp32, bf16, fp16 };
    static Precision precision() {
        const char *value = std::getenv("MN_NANO_PRECISION");
        if (!value || !std::strcmp(value,"fp32")) return Precision::fp32;
        if (!std::strcmp(value,"bf16")) return Precision::bf16;
        if (!std::strcmp(value,"fp16")) return Precision::fp16;
        throw std::runtime_error("MN_NANO_PRECISION must be fp32, bf16 or fp16");
    }
    const Precision mode = precision();
    const bool mixed = mode != Precision::fp32;
    std::uint64_t remaining = arena_budget();
    std::uint64_t work = 2000000000;
    struct Matrix {
        DeviceBuffer buf;
        unsigned id = 0, rows = 0, cols = 0;
        DevicePtr ptr() const { return buf.handle_value(); }
        void require(unsigned r, unsigned c) const {
            if (r != rows || c != cols) throw std::runtime_error("VJP shape mismatch");
        }
        unsigned count() const { return rows * cols; }
    } slots[80];
    unsigned used = 0, next_id = 1, persistent = 0, uploads = 0;
    static constexpr unsigned blocks = 6;
    DevicePtr bad = 0, norm = 0;
    const std::uint64_t budget = remaining;
    // MNG4 tensor traffic includes index bytes and scalar results, not status,
    // IDs, launch arguments or framing. Syncs count explicit context barriers.
    std::uint64_t h2d = 0, d2h = 0, uploads_count = 0, downloads = 0;
    std::uint64_t launches = 0, syncs = 0, peak = 0, reuses = 0;
    DeviceSession &gpu;

    static std::size_t bytes(unsigned rows, unsigned cols) {
        if (!rows || rows > 3*H || !cols || cols > H) throw std::runtime_error("VJP extent limit");
        return std::size_t(rows) * cols * sizeof(float);
    }
    Matrix &allocate(unsigned rows, unsigned cols, bool scratch = false) {
        const auto size = bytes(rows, cols);
        if (used == sizeof slots / sizeof slots[0] || !next_id) throw std::runtime_error("VJP slot or ID limit");
        auto &s = slots[used++];
        // Repeated passes allocate in the same order. Never expose capacity as
        // logical length, and release idle reservations under budget pressure.
        if (s.buf.size() == size) {
            ++reuses;
        } else {
            remaining += s.buf.size();
            s.buf.close();
            for (unsigned j = used; size > remaining && j < sizeof slots / sizeof slots[0]; ++j) {
                remaining += slots[j].buf.size();
                slots[j].buf.close();
            }
            if (size > remaining) throw std::runtime_error("VJP byte limit");
            s.buf.allocate(size);
            remaining -= size;
            peak = std::max(peak, budget - remaining);
        }
        s.id = scratch ? 0 : next_id++;
        s.rows = rows;
        s.cols = cols;
        return s;
    }
    const Matrix &get(unsigned id) const {
        for (unsigned i = 0; id && i < used; ++i)
            if (slots[i].id == id) return slots[i];
        throw std::runtime_error("invalid VJP handle");
    }
    void charge(std::uint64_t cost) {
        if (cost > work) throw std::runtime_error("VJP work limit");
        work -= cost;
    }
    void sync() {
        call("cuCtxSynchronize");
        ++syncs;
    }
    template<typename... Args>
    void launch(const char *name, unsigned count, Args... args) {
        gpu.vjp_launch(name, count, args...);
        ++launches;
    }
    void copy_in(const Matrix &dst, const void *src, std::size_t size) {
        call("cuMemcpyHtoD_v2", dst.ptr(), src, size);
        h2d += size;
        ++uploads_count;
        sync();
    }
    void copy_out(void *dst, DevicePtr src, std::size_t size) {
        call("cuMemcpyDtoH_v2", dst, src, size);
        d2h += size;
        ++downloads;
    }
    DevicePtr indices(unsigned steps, unsigned classes) {
        std::vector<unsigned char> ids(steps);
        read_exact(ids.data(), steps);
        for (auto i : ids) if (i >= classes) throw std::runtime_error("VJP index out of range");
        auto &s = allocate(steps, 1, true);
        copy_in(s, ids.data(), steps);
        return s.ptr();
    }
    void project(unsigned m, unsigned k, unsigned n, DevicePtr x, DevicePtr w,
                 DevicePtr bias, DevicePtr out, DevicePtr reset = 0) {
        // Four warps per VJP block, one warp per padded output tile.
        unsigned threads = ((m+15)/16)*((n+15)/16)*32;
        launch(mode == Precision::fp16 ? "mn_nano_gemm_fp16" : "mn_nano_gemm_bf16",
               threads, m,k,n,x,w,bias,out,reset,bad);
    }
    void done(std::vector<unsigned> ids) {
        if (mixed) {
            for (auto id : ids) {
                const auto &y = get(id);
                launch("mn_nano_finite", y.count(), y.count(), y.ptr(), bad);
            }
            check_training();
        } else sync();
        write_success_typed(ids);
    }
    // Errors terminate the session, so a set failure flag is never reused.
    void check_training() {
        sync();
        unsigned failed;
        call("cuMemcpyDtoH_v2", static_cast<void*>(&failed), bad, sizeof failed);
        if (failed) throw std::runtime_error("invalid or nonfinite Nano training state");
    }
    void init_training() {
        if (persistent || used != 3*blocks || uploads != used)
            throw std::runtime_error("expected 18 Nano uploads");
        const unsigned e = slots[0].cols, h = slots[2].cols;
        if (e > E) throw std::runtime_error("Nano embedding limit");
        slots[0].require(264,e);
        slots[1].require(3*h,e);
        slots[2].require(3*h,h);
        slots[3].require(3*h,1);
        slots[4].require(264,h);
        slots[5].require(264,1);
        std::vector<unsigned> ids;
        for (unsigned i = 0; i < blocks; ++i) {
            const auto &w = slots[i];
            slots[blocks+i].require(w.rows,w.cols);
            slots[2*blocks+i].require(w.rows,w.cols);
            charge(3ull*w.count());
            ids.push_back(allocate(w.rows,w.cols).id);
        }
        for (unsigned i = 0; i < blocks; ++i) allocate(slots[i].rows,slots[i].cols,true);
        bad = allocate(1,1,true).ptr();
        norm = allocate(1,1,true).ptr();
        call("cuMemsetD32_v2", bad, 0u, std::size_t(1));
        sync();
        for (unsigned i = 0; i < blocks; ++i) {
            unsigned n = slots[i].count();
            launch("mn_train_init", n, n, slots[i].ptr(), slots[2*blocks+i].ptr(),
                   slots[3*blocks+i].ptr(), slots[4*blocks+i].ptr(), bad, unsigned(mode == Precision::fp16));
        }
        check_training();
        persistent = used;
        write_success_typed(ids);
    }
    void accumulate() {
        unsigned ids[blocks];
        read_exact(ids, sizeof ids);
        for (unsigned i = 0; i < blocks; ++i) {
            const auto &g = get(ids[i]), &w = slots[i];
            if (i == 3 || i == 5) {
                if (g.count() != w.count()) throw std::runtime_error("Nano bias gradient length");
            } else g.require(w.rows,w.cols);
            charge(w.count());
        }
        for (unsigned i = 0; i < blocks; ++i) {
            unsigned n = slots[i].count();
            launch("mn_train_add", n, n, get(ids[i]).ptr(), slots[4*blocks+i].ptr(), bad);
        }
        check_training();
        used = persistent;
        write_success({});
    }
    void update(unsigned divisor) {
        float args[4];
        read_exact(args, sizeof args);
        const auto [rate,clip,c1,c2] = args;
        if (!(rate > 0 && rate <= 1 && clip >= 0 && std::isfinite(clip) &&
              c1 > 0 && c1 <= 1 && c2 > 0 && c2 <= 1))
            throw std::runtime_error("invalid Nano AdamW parameters");
        const float inv = 1.0f / divisor;
        for (unsigned i = 0; i < blocks; ++i) {
            unsigned n = slots[i].count();
            charge(48ull*n);
            launch("mn_train_norm", 1, i, n, slots[4*blocks+i].ptr(), inv, norm);
        }
        // Recompute instead of reserving three more full state copies. All six
        // blocks must pass validation before any master or moment is changed.
        for (unsigned commit = 0; commit <= 1; ++commit) {
            for (unsigned i = 0; i < blocks; ++i) {
                unsigned n = slots[i].count();
                launch("mn_train_adam", n, n, slots[i].ptr(), slots[blocks+i].ptr(),
                       slots[2*blocks+i].ptr(), slots[3*blocks+i].ptr(), slots[4*blocks+i].ptr(),
                       inv, rate, clip, c1, c2, norm, bad, commit, unsigned(mode == Precision::fp16));
            }
            check_training();
        }
        float result;
        copy_out(&result, norm, sizeof result);
        write_success_typed(std::vector<float>{result});
    }
public:
    explicit ReverseArena(DeviceSession &session) : gpu(session) {}
    void close() { for (auto &s : slots) s.buf.close(); }
    void request(unsigned length) {
        if (length < HEADER_BYTES || length > HEADER_BYTES + max_bytes)
            throw std::runtime_error("VJP frame limit");
        unsigned fields[4];
        read_exact(fields, sizeof fields);
        const auto [op, a, b, c] = fields;
        const auto extra = length - HEADER_BYTES;
        if (op == 1) {
            if (c || extra != bytes(a,b)) throw std::runtime_error("invalid VJP upload");
            auto &s = allocate(a,b);
            std::vector<float> data(extra / sizeof(float));
            read_exact(data.data(), extra);
            for (float v : data) if (!std::isfinite(v)) throw std::runtime_error("nonfinite VJP input");
            copy_in(s, data.data(), extra);
            ++uploads;
            write_success_typed(std::vector<unsigned>{s.id});
            return;
        }
        if (op >= 13 && op <= 16) {
            if (b || c || (op != 15 && a)) throw std::runtime_error("invalid Nano header");
            if (op == 13 && !extra) return init_training();
            if (op == 14 && persistent && extra == blocks*sizeof(unsigned)) return accumulate();
            if (op == 15 && persistent && a && extra == 4*sizeof(float)) return update(a);
            if (op == 16 && !extra)
                return write_success_typed(std::vector<std::uint64_t>{h2d,d2h,uploads_count,downloads,
                                                                     launches,syncs,peak,reuses});
            throw std::runtime_error("invalid Nano request or state");
        }
        const auto &x = get(a);
        const unsigned t = x.rows;
        if (op == 2) {
            if (extra || b || c) throw std::runtime_error("invalid VJP download");
            const auto size = x.buf.size();
            std::vector<float> data(size / sizeof(float));
            copy_out(data.data(), x.ptr(), size);
            for (float v : data) if (!std::isfinite(v)) throw std::runtime_error("nonfinite VJP output");
            write_u32(static_cast<unsigned>(1 + size));
            write_status(STATUS_OK);
            write_exact(data.data(), size);
            if (std::fflush(stdout)) throw std::runtime_error("output failure");
            return;
        }
        if (t > T) throw std::runtime_error("VJP sequence limit");
        if (mixed && !bad) {
            bad = allocate(1,1,true).ptr();
            call("cuMemsetD32_v2", bad, 0u, std::size_t(1));
            sync();
        }
        switch (op) {
        case 3: {
            if (extra != t || b || c || x.cols > C) throw std::runtime_error("invalid CE VJP");
            charge(4ull*t*x.cols);
            auto ids = indices(t, x.cols);
            auto &dy = allocate(t, x.cols);
            launch("mn_ce_vjp", t, t, x.cols, x.ptr(), ids, dy.ptr());
            done({dy.id});
            break;
        }
        case 4: {
            const auto &w = get(b), &dy = get(c);
            if (extra || w.rows > C) throw std::runtime_error("invalid affine VJP");
            w.require(dy.cols, x.cols);
            dy.require(t, w.rows);
            charge(std::uint64_t(t)*w.rows*(2*x.cols+1));
            auto &dx = allocate(t,x.cols), &dw = allocate(w.rows,w.cols), &db = allocate(1,w.rows);
            launch("mn_affine_vjp", std::max(t,w.rows)*x.cols, t, x.cols, w.rows,
                           x.ptr(), w.ptr(), dy.ptr(), dx.ptr(), dw.ptr(), db.ptr());
            done({dx.id,dw.id,db.id});
            break;
        }
        case 5: {
            if (extra != 5*sizeof(unsigned) || x.cols > E) throw std::runtime_error("invalid GRU VJP");
            unsigned ids[5];
            read_exact(ids, sizeof ids);
            const auto &hs = get(b), &df = get(c);
            const auto &z = get(ids[0]), &r = get(ids[1]), &n = get(ids[2]);
            const auto &wi = get(ids[3]), &wh = get(ids[4]);
            const unsigned h = hs.cols, e = x.cols;
            for (auto s : {&hs,&df,&z,&r,&n}) s->require(t,h);
            wi.require(3*h,e);
            wh.require(3*h,h);
            charge(std::uint64_t(t)*h*(6*(e+h)+32));
            auto &pre = allocate(t*3,h,true), &dh = allocate(1,h,true);
            auto &dx = allocate(t,e), &dwi = allocate(3*h,e), &dwh = allocate(3*h,h), &db = allocate(3*h, 1);
            for (unsigned i = t; i-- > 0;) {
                launch("mn_gru_gates", h, i,t,h,hs.ptr(),z.ptr(),n.ptr(),df.ptr(),dh.ptr(),pre.ptr());
                launch("mn_gru_reset", h, i,h,hs.ptr(),r.ptr(),wh.ptr(),dh.ptr(),pre.ptr());
                launch("mn_gru_carry", h, i,h,wh.ptr(),pre.ptr(),dh.ptr());
            }
            launch("mn_gru_inputs", t*e, t,e,h,wi.ptr(),pre.ptr(),dx.ptr());
            launch("mn_gru_params", 3*h*std::max(h,e), t,e,h,x.ptr(),hs.ptr(),r.ptr(),pre.ptr(),
                           dwi.ptr(),dwh.ptr(),db.ptr());
            done({dx.id,dwi.id,dwh.id,db.id});
            break;
        }
        case 6: {
            float decay;
            std::memcpy(&decay, &c, sizeof decay);
            if (extra || !b || b > T || !(decay >= 0 && decay <= 1))
                throw std::runtime_error("invalid patch VJP");
            const unsigned npatch = (t + b - 1) / b;
            charge(std::uint64_t(t)*(x.cols+npatch+1));
            auto &sums = allocate(t,1,true), &out = allocate(t,1);
            launch("mn_row_sums", t, t,x.cols,x.ptr(),sums.ptr());
            launch("mn_patch_vjp", 1, t,b,decay,sums.ptr(),out.ptr());
            done({out.id});
            break;
        }
        case 7: {
            if (extra != t || !c || c > C || x.cols > E) throw std::runtime_error("invalid embedding VJP");
            const auto &path = get(b);
            path.require(t,1);
            charge((t+c)*x.cols+t);
            auto ids = indices(t,c);
            auto &out = allocate(c,x.cols);
            launch("mn_embedding_vjp", x.cols, t,x.cols,c,ids,x.ptr(),path.ptr(),out.ptr());
            done({out.id});
            break;
        }
        case 8: {
            if (!b || b > T || c || extra != b || x.rows > C || x.cols > E)
                throw std::runtime_error("invalid embedding forward");
            charge(b*(x.cols+1));
            auto ids = indices(b,x.rows);
            auto &xs = allocate(b,x.cols);
            launch("mn_embedding_forward", b*x.cols, b,x.cols,x.ptr(),ids,xs.ptr());
            done({xs.id});
            break;
        }
        case 9: {
            if (extra != sizeof(unsigned) || x.cols > E) throw std::runtime_error("invalid GRU forward");
            const auto &wi = get(b), &wh = get(c), &bi = get(read_u32());
            const unsigned h = wh.cols, e = x.cols;
            wi.require(3*h,e);
            wh.require(3*h,h);
            bi.require(3*h,1);
            charge(std::uint64_t(t)*h*(3*(e+h)+h+16));
            auto &hs = allocate(t,h), &z = allocate(t,h), &r = allocate(t,h), &n = allocate(t,h);
            if (mixed) {
                auto pre = allocate(3*t,h,true).ptr(), rec = allocate(2,h,true).ptr();
                project(t,e,3*h,x.ptr(),wi.ptr(),bi.ptr(),pre);
                const auto stride = h*sizeof(float);
                for (unsigned i = 0; i < t; ++i) {
                    const auto prev = i ? hs.ptr() + (i-1)*stride : 0;
                    if (i) project(1,h,2*h,prev,wh.ptr(),0,rec);
                    launch("mn_nano_gates", 2*h, i,h,pre,rec,z.ptr(),r.ptr(),bad);
                    if (i) project(1,h,h,prev,wh.ptr()+2*h*stride,0,rec,r.ptr()+i*stride);
                    launch("mn_nano_state", h, i,h,pre,rec,z.ptr(),n.ptr(),hs.ptr(),bad);
                }
            } else for (unsigned i = 0; i < t; ++i) {
                launch("mn_gru_forward_gates", 2*h, i,e,h,x.ptr(),wi.ptr(),wh.ptr(),bi.ptr(),
                               hs.ptr(),z.ptr(),r.ptr());
                launch("mn_gru_forward_state", h, i,e,h,x.ptr(),wi.ptr(),wh.ptr(),bi.ptr(),
                               hs.ptr(),z.ptr(),r.ptr(),n.ptr());
            }
            done({hs.id,z.id,r.id,n.id});
            break;
        }
        case 10: {
            const auto &xs = get(b);
            if (extra != sizeof(float) || !c || c > T || xs.rows != t || xs.cols > E)
                throw std::runtime_error("invalid patch forward");
            float decay;
            read_exact(&decay, sizeof decay);
            if (!(decay >= 0 && decay <= 1)) throw std::runtime_error("invalid patch decay");
            charge(std::uint64_t(t)*(x.cols+t+3*(t/c)+1));
            auto &fused = allocate(t,x.cols);
            launch("mn_patch_forward", t, t,x.cols,xs.cols,c,decay,x.ptr(),xs.ptr(),fused.ptr());
            done({fused.id});
            break;
        }
        case 11: {
            const auto &head = get(b), &hb = get(c);
            if (extra || head.rows > C) throw std::runtime_error("invalid affine forward");
            head.require(head.rows,x.cols);
            hb.require(head.rows,1);
            charge(std::uint64_t(t)*head.rows*(x.cols+1));
            auto &logits = allocate(t,head.rows);
            if (mixed) project(t,x.cols,head.rows,x.ptr(),head.ptr(),hb.ptr(),logits.ptr());
            else launch("mn_affine_forward", t*head.rows, t,x.cols,head.rows,x.ptr(),head.ptr(),
                           hb.ptr(),logits.ptr());
            done({logits.id});
            break;
        }
        case 12: {
            if (extra != t || b || c || x.cols > C) throw std::runtime_error("invalid CE forward");
            charge(4ull*t*x.cols);
            auto ids = indices(t,x.cols);
            auto &loss = allocate(1,1);
            launch("mn_ce_forward", 1, t,x.cols,x.ptr(),ids,loss.ptr());
            done({loss.id});
            break;
        }
        default: throw std::runtime_error("invalid VJP opcode");
        }
    }
};


static void execute_mng3() {
    DeviceSession session(device_ordinal(), ptx_path());
    ResidentPool pool;
    write_success({});

    // Buffer for peeking at potential MNG4 magic
    unsigned char peek_buf[4];

    while (true) {
        // Read 4 bytes - could be length or MNG4 magic
        size_t amount = std::fread(peek_buf, 1, 4, stdin);
        if (amount == 0) {
            if (std::feof(stdin)) break;
            throw std::runtime_error("device input failure");
        }
        if (amount != 4) throw std::runtime_error("truncated session frame");

        // Check if it's MNG4 magic (protocol switch to VJP mode)
        if (!std::memcmp(peek_buf, "MNG4", 4)) {
            pool.close(); // MNG4 owns a new handle namespace and memory budget.
            ReverseArena arena(session);
            write_success({});
            unsigned length;
            while (read_u32_allow_eof(length)) {
                if (!length) {
                    arena.close();
                    session.close();
                    write_success({});
                    return;
                }
                arena.request(length);
            }
            return;
        }

        // Not MNG4, treat as length
        unsigned length = le32(peek_buf);
        if (!length) {
            pool.close();
            session.close();
            write_success({});
            return;
        }
        pool.request(session, length);
    }
}

static void execute_mng4() {
    DeviceSession session(device_ordinal(), ptx_path());
    ReverseArena arena(session);
    write_success({});
    unsigned length;
    while (read_u32_allow_eof(length)) {
        if (!length) {
            arena.close();
            session.close();
            write_success({});
            return;
        }
        arena.request(length);
    }
}

static void execute_mng2() {
    const auto length = read_u32();
    if (length != HEADER_BYTES) throw std::runtime_error("invalid session handshake");
    unsigned fields[4];
    read_exact(fields, sizeof fields);
    if (fields[0] != 0 || fields[1] != 0 || fields[2] != 0 || fields[3] != 0)
        throw std::runtime_error("invalid session handshake");
    const auto budget = setting("MN_CUDA_BUDGET_BYTES", 24000000);
    DeviceSession session(device_ordinal(), ptx_path());
    write_success(std::vector<double>{});
    std::size_t remaining_work = MAX_WORK;
    unsigned request_bytes;
    while (read_u32_allow_eof(request_bytes)) {
        if (request_bytes == 0) {
            session.close();
            write_success(std::vector<double>{});
            return;
        }
        if (request_bytes < HEADER_BYTES || request_bytes > REQUEST_MAX_BYTES)
            throw std::runtime_error("session request exceeds transport bound");
        read_exact(fields, sizeof fields);
        const auto [op, m, k, n] = fields;
        int dtype = dtype_from_op(op);
        const auto sizes = layout(op, m, k, n, dtype);

        std::size_t elem_size = (dtype == 2) ? sizeof(half) : (dtype == 1) ? sizeof(__nv_bfloat16) : sizeof(double);
        const auto expected = HEADER_BYTES + (sizes.left + sizes.right) * elem_size;
        if (request_bytes != expected)
            throw std::runtime_error("session request length mismatch");
        check_budget(sizes, budget, dtype);
        const auto work = base_op(op) == 5 ? sizes.count * k : sizes.left;
        if (work > remaining_work) throw std::runtime_error("CUDA session work limit");
        remaining_work -= work;

        if (dtype == 1) { // BF16
            std::vector<__nv_bfloat16> a(sizes.left), b(sizes.right), result(sizes.count);
            read_exact(a.data(), sizes.left * sizeof(__nv_bfloat16));
            read_exact(b.data(), sizes.right * sizeof(__nv_bfloat16));
            session.execute_bf16(op, m, k, n, a, b, result);
            write_success_typed(result);
        } else if (dtype == 2) { // FP16
            std::vector<half> a(sizes.left), b(sizes.right), result(sizes.count);
            read_exact(a.data(), sizes.left * sizeof(half));
            read_exact(b.data(), sizes.right * sizeof(half));
            session.execute_fp16(op, m, k, n, a, b, result);
            write_success_typed(result);
        } else { // F64
            std::vector<double> a(sizes.left), b(sizes.right), result(sizes.count);
            read_exact(a.data(), sizes.left * sizeof(double));
            read_exact(b.data(), sizes.right * sizeof(double));
            session.execute(op, m, k, n, a, b, result);
            write_success(result);
        }
    }
    session.close();
}

int main() {
    static_assert(sizeof(unsigned) == 4 && sizeof(double) == 8 && sizeof(void*) == 8);
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
#endif
    bool session = false;
    try {
        char magic[4];
        read_exact(magic, sizeof magic);
        if (!std::memcmp(magic, "MNG1", 4)) {
            execute_mng1();
            return 0;
        }
        if (!std::memcmp(magic, "MNG3", 4)) {
            session = true;
            execute_mng3();
            return 0;
        }
        if (!std::memcmp(magic, "MNG4", 4)) {
            session = true;
            execute_mng4();
            return 0;
        }
        if (std::memcmp(magic, "MNG2", 4)) throw std::runtime_error("invalid request");
        session = true;
        execute_mng2();
        return 0;
    } catch (const std::exception &e) {
        if (session) write_error(e.what());
        else std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
