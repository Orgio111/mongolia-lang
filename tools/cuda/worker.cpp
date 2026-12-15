// Linux x86-64 CUDA Driver ABI worker.
// MNG1 keeps the original one-request wire format. MNG2 keeps one
// context, module, stream and event alive for all requests in one session.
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

static Layout layout(unsigned op, unsigned m, unsigned k, unsigned n) {
    if (op < 1 || op > 6 || (op < 5 && n != k) || (op == 6 && n != 1))
        throw std::runtime_error("invalid tensor operation");
    const auto left = area(m, k);
    const auto right = op == 6 ? 0 : op == 5 ? area(k, n) : left;
    const auto count = op == 6 ? 1 : op == 5 ? area(m, n) : left;
    if (op == 5 && count > MAX_WORK / k)
        throw std::runtime_error("matrix work limit");
    const auto request_bytes = HEADER_BYTES + (left + right) * sizeof(double);
    const auto response_bytes = 1 + count * sizeof(double);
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
public:
    DeviceBuffer() = default;
    void allocate(std::size_t bytes) {
        if (handle || !bytes) throw std::runtime_error("invalid device allocation");
        call("cuMemAlloc_v2", &handle, bytes);
    }
    DevicePtr handle_value() const { return handle; }
    void close() { if (handle) call("cuMemFree_v2", std::exchange(handle, 0)); }
    ~DeviceBuffer() noexcept { try { close(); } catch (...) {} }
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
    void *element = nullptr;
    void *matmul = nullptr;
    void *sum = nullptr;
public:
    explicit DeviceSession(int ordinal, const std::filesystem::path &ptx)
        : driver(), context(device_handle(ordinal)), module(ptx) {
        call("cuStreamCreate", &stream, 1u);
        call("cuEventCreate", &event, 2u);
        call("cuModuleGetFunction", &element, module.handle_value(), "mn19_element");
        call("cuModuleGetFunction", &matmul, module.handle_value(), "mn19_matmul");
        call("cuModuleGetFunction", &sum, module.handle_value(), "mn19_sum");
    }

    void close() {
        // Destroying the context releases its stream and event.
        module.close();
        context.close();
    }

    void execute(unsigned op, unsigned m, unsigned k, unsigned n,
                 const std::vector<double> &a, const std::vector<double> &b,
                 std::vector<double> &result) {
        DeviceBuffer left, right, output;
        left.allocate(a.size() * sizeof(double));
        if (!b.empty()) right.allocate(b.size() * sizeof(double));
        output.allocate(result.size() * sizeof(double));
        call("cuMemcpyHtoD_v2", left.handle_value(), static_cast<const void*>(a.data()),
             a.size() * sizeof(double));
        if (!b.empty())
            call("cuMemcpyHtoD_v2", right.handle_value(), static_cast<const void*>(b.data()),
                 b.size() * sizeof(double));
        // Complete pageable-host uploads before the nonblocking stream reads.
        call("cuCtxSynchronize");
        DevicePtr da = left.handle_value();
        DevicePtr db = right.handle_value();
        DevicePtr out = output.handle_value();
        unsigned length = static_cast<unsigned>(a.size());
        void *element_args[]{&op, &length, &da, &db, &out};
        void *matrix_args[]{&m, &k, &n, &da, &db, &out};
        void *sum_args[]{&length, &da, &out};
        void *kernel = op == 5 ? matmul : op == 6 ? sum : element;
        unsigned lanes = op == 6 ? 1 : 128;
        call("cuLaunchKernel", kernel,
             static_cast<unsigned>((result.size() + lanes - 1) / lanes), 1u, 1u,
             lanes, 1u, 1u, 0u, stream,
             op == 5 ? matrix_args : op == 6 ? sum_args : element_args,
             static_cast<void**>(nullptr));
        call("cuEventRecord", event, stream);
        call("cuEventSynchronize", event);
        call("cuMemcpyDtoH_v2", static_cast<void*>(result.data()), out,
             result.size() * sizeof(double));
        output.close();
        right.close();
        left.close();
    }
};

static std::filesystem::path ptx_path() {
    return std::filesystem::canonical("/proc/self/exe").parent_path() / "mn19.ptx";
}

static void write_success(const std::vector<double> &result) {
    const auto bytes = result.size() * sizeof(double);
    if (bytes + 1 > RESPONSE_MAX_BYTES) throw std::runtime_error("response exceeds transport bound");
    write_u32(static_cast<unsigned>(bytes + 1));
    write_status(STATUS_OK);
    write_exact(result.data(), bytes);
    if (std::fflush(stdout)) throw std::runtime_error("output failure");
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

static void check_budget(Layout sizes, std::uint64_t budget) {
    const auto bytes = (sizes.left + sizes.right + sizes.count) * sizeof(double);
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
        const auto sizes = layout(op, m, k, n);
        const auto expected = HEADER_BYTES + (sizes.left + sizes.right) * sizeof(double);
        if (request_bytes != expected)
            throw std::runtime_error("session request length mismatch");
        check_budget(sizes, budget);
        const auto work = op == 5 ? sizes.count * k : sizes.left;
        if (work > remaining_work) throw std::runtime_error("CUDA session work limit");
        remaining_work -= work;
        std::vector<double> a(sizes.left), b(sizes.right), result(sizes.count);
        read_exact(a.data(), sizes.left * sizeof(double));
        read_exact(b.data(), sizes.right * sizeof(double));
        session.execute(op, m, k, n, a, b, result);
        write_success(result);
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
