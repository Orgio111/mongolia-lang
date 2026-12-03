// Linux x86-64 CUDA Driver ABI. A process owns one primary operation/context.
// Exiting the process also releases resources after a failed driver call.
#include <charconv>
#include <cstdlib>
#include <string_view>
#include <utility>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>
#include <vector>

using DevicePtr = std::uint64_t;
static void *driver;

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
        throw std::runtime_error("truncated tensor request");
}

static std::size_t area(unsigned rows, unsigned cols) {
    if (!rows || !cols || rows > 1000000 / cols)
        throw std::runtime_error("invalid tensor extent");
    return std::size_t(rows) * cols;
}

// The context owns all its allocations, modules, streams and events as a region.
class Context {
    void *handle = nullptr;
public:
    explicit Context(int device) { call("cuCtxCreate_v2", &handle, 0u, device); }
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    void close() { if (handle) call("cuCtxDestroy_v2", std::exchange(handle, nullptr)); }
    ~Context() noexcept { try { close(); } catch (...) { /* process exit is the last cleanup boundary */ } }
};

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

static void execute() {
    char magic[4];
    read_exact(magic, sizeof magic);
    if (std::memcmp(magic, "MNG1", 4)) throw std::runtime_error("invalid request");
    unsigned fields[4];
    read_exact(fields, sizeof fields);
    auto [op, m, k, n] = fields;
    if (op < 1 || op > 6 || (op < 5 && n != k) || (op == 6 && n != 1))
        throw std::runtime_error("invalid tensor operation");
    auto left = area(m,k);
    auto right = op == 6 ? 0 : op == 5 ? area(k,n) : left;
    auto count = op == 6 ? 1 : op == 5 ? area(m,n) : left;
    if (op == 5 && count > 1000000 / k) throw std::runtime_error("matrix work limit");
    // Each extent has already been bounded to one million elements.
    if ((left + right + count) * sizeof(double) > setting("MN_CUDA_BUDGET_BYTES", 24000000))
        throw std::runtime_error("CUDA tensor payload exceeds budget");
    const auto ordinal = setting("MN_CUDA_DEVICE", 0);
    if (ordinal > INT32_MAX) throw std::runtime_error("invalid CUDA device ordinal");
    std::vector<double> a(left), b(right), result(count);
    read_exact(a.data(), left * sizeof(double));
    read_exact(b.data(), right * sizeof(double));
    if (std::getc(stdin) != EOF || std::ferror(stdin)) throw std::runtime_error("invalid request end");

    driver = dlopen("libcuda.so.1", RTLD_LOCAL | RTLD_NOW);
    if (!driver) throw std::runtime_error("CUDA driver unavailable");
    call("cuInit", 0u);
    int device;
    void *module, *kernel, *stream, *event;
    call("cuDeviceGet", &device, static_cast<int>(ordinal));
    Context context(device);
    call("cuStreamCreate", &stream, 1u);
    call("cuEventCreate", &event, 2u);
    const auto path = std::filesystem::canonical("/proc/self/exe").parent_path() / "mn19.ptx";
    call("cuModuleLoad", &module, path.c_str());
    call("cuModuleGetFunction", &kernel, module, op == 5 ? "mn19_matmul" : op == 6 ? "mn19_sum" : "mn19_element");
    DevicePtr da, db=0, output;
    call("cuMemAlloc_v2", &da, left * sizeof(double));
    call("cuMemcpyHtoD_v2", da, static_cast<const void*>(a.data()), left * sizeof(double));
    if (right) {
        call("cuMemAlloc_v2", &db, right * sizeof(double));
        call("cuMemcpyHtoD_v2", db, static_cast<const void*>(b.data()), right * sizeof(double));
    }
    call("cuMemAlloc_v2", &output, count * sizeof(double));
    call("cuCtxSynchronize"); // Complete pageable-host uploads before the nonblocking stream reads.
    unsigned length = static_cast<unsigned>(left);
    void *element[]{&op,&length,&da,&db,&output};
    void *matrix[]{&m,&k,&n,&da,&db,&output};
    void *sum[]{&length,&da,&output};
    unsigned lanes = op == 6 ? 1 : 128;
    call("cuLaunchKernel", kernel, static_cast<unsigned>((count+lanes-1)/lanes), 1u, 1u, lanes, 1u, 1u,
         0u, stream, op == 5 ? matrix : op == 6 ? sum : element, static_cast<void**>(nullptr));
    call("cuEventRecord", event, stream);
    call("cuEventSynchronize", event);
    call("cuMemcpyDtoH_v2", static_cast<void*>(result.data()), output, count * sizeof(double));
    call("cuMemFree_v2", output);
    if (right) call("cuMemFree_v2", db);
    call("cuMemFree_v2", da);
    call("cuModuleUnload", module);
    context.close();
    if (std::fwrite(result.data(), sizeof(double), count, stdout) != count || std::fflush(stdout))
        throw std::runtime_error("output failure");
}

int main() {
    static_assert(sizeof(unsigned) == 4 && sizeof(double) == 8 && sizeof(void*) == 8);
    try { execute(); }
    catch (const std::exception &e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
