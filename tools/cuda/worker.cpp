// Linux x86-64 CUDA Driver ABI worker.
// MNG1 keeps the original one-request wire format. MNG2 keeps one
// context, module, stream and event alive for all requests in one session.
// Buffer pooling: device buffers are cached and reused across operations.
// Data types: F64 (base ops 1-6), BF16 (ops 9-14), FP16 (ops 17-22)
#include <charconv>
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
    }

    void close() {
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

        DevicePtr da = left.handle_value();
        DevicePtr db = right.handle_value();
        DevicePtr out = output.handle_value();

        unsigned length = static_cast<unsigned>(a.size());
        void *element_args[]{&op, &length, &da, &db, &out};
        void *matrix_args[]{&m, &k, &n, &da, &db, &out};
        void *sum_args[]{&length, &da, &out};
        void *kernel = op == 5 ? matmul_f64 : op == 6 ? sum_f64 : element_f64;

        if (op == 5) {
            // Simple 1-thread-per-output for f64 matmul
            unsigned block_x = 128;
            unsigned grid_x = (static_cast<unsigned>(result.size()) + block_x - 1) / block_x;
            launch_simple_kernel(kernel, matrix_args, grid_x, block_x);
        } else {
            unsigned lanes = op == 6 ? 1 : 128;
            launch_simple_kernel(kernel, op == 6 ? sum_args : element_args,
                                 static_cast<unsigned>((result.size() + lanes - 1) / lanes), lanes);
        }
        call("cuEventRecord", event, stream);
        call("cuEventSynchronize", event);
        call("cuMemcpyDtoH_v2", static_cast<void*>(result.data()), out,
             result.size() * sizeof(double));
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
        void *matrix_args[]{&m, &k, &n, &da, &db, &out};
        void *sum_args[]{&length, &da, &out};
        void *kernel = base_op == 5 ? matmul_bf16 : base_op == 6 ? sum_bf16 : element_bf16;

        if (base_op == 5) {
            launch_wmma_kernel(kernel, matrix_args, m, n);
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
        void *matrix_args[]{&m, &k, &n, &da, &db, &out};
        void *sum_args[]{&length, &da, &out};
        void *kernel = base_op == 5 ? matmul_fp16 : base_op == 6 ? sum_fp16 : element_fp16;

        if (base_op == 5) {
            launch_wmma_kernel(kernel, matrix_args, m, n);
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
