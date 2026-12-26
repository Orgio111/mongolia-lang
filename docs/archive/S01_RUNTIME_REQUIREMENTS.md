# S01 — Runtime Requirements

**Commit:** `589b1c9117569dd5e32e3303ffea038369a5247c`

## Language implementation

All runtime services must be implementable from .mn + C shim only after bootstrap. Required before Stage 1.

| Service | Interface | Implementer | Notes |
|---------|-----------|------------|-------|
| Memory allocator | `alloc(size: usize, align: usize) -> usize`, `free(ptr: usize)` | C shim (`libmn_runtime.a`) over `malloc`/`free` | .mn cannot call OS directly |
| Byte buffer | `push_byte(buf: &mut Array<u8>, b: u8)`, `len(buf: Array<u8>) -> usize` | .mn | dynamic array |
| File read | `read(path: String) -> (Array<u8>, usize)` | C shim over POSIX `open/read/close` / Win32 | returns bytes + length |
| File write | `write(path: String, data: Array<u8>)` | C shim over POSIX `open/write/close` / Win32 | truncate if exists |
| CLI args | `argc() -> usize`, `argv(i: usize) -> String` | C shim over `main(argc, argv)` | first arg after program name |
| Exit code | `exit(code: usize)` | C shim over `exit()` | terminate process |
| Console print | `print(s: String)`, `println(s: String)`, `print_err(s: String)` | C shim over `stdio` | diagnostics |
| Timer / RNG | None in bootstrap compiler | Enforced — no nondeterminism | |

## C shim (compiled into Stage 1 binary)

- `libmn_runtime.a` contains: `mn_runtime_alloc`, `mn_runtime_free`, `mn_runtime_read`, `mn_runtime_write`, `mn_runtime_exit`, `mn_runtime_print`, `mn_runtime_print_err`, `mn_runtime_argc`, `mn_runtime_argv`.
- Exported as C functions, callable from .mn via FFI.
- All other runtime functionality (e.g. Vec/String growth) built on top of allocator + buffer primitives.

## Stage 0 vs Stage 1+

- **Stage 0 (Rust):** uses `std` Vec/HashMap/Option/Result directly.
- **Stage 1+ (.mn):** calls the C shim for all allocation, IO, exit; .mn side implements data structures on top of these primitives.
- **Goal:** After Stage 2, the C shim remains as the only non-.mn dependency; all compiler data structures are pure .mn.

## Platform notes

| Platform | Required C support |
|----------|-------------------|
| Linux x86_64 | `clang`, libc, `dlopen` not needed |
| Linux AArch64 | same |
| macOS x86_64/AArch64 | same (but Apple linker/sysroot blocks cross-compile) |
| Windows | Win32 API shim for file IO, exit, args |

## Minimal C runtime stub

```c
// mn_runtime_stub.c
#include <stdlib.h>
#include <stdio.h>
#include <unistd.h>

extern "C" size_t mn_runtime_alloc(size_t size, size_t align) {
    // simple bump‑allocator or malloc wrapper
    return (size_t)malloc(size);
}

extern "C" void mn_runtime_free(size_t ptr) {
    free((void*)ptr);
}

extern "C" size_t mn_runtime_read(const char* path, char* out, size_t max) {
    // open + read + close
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    size_t n = read(fd, out, max);
    close(fd);
    return n;
}

extern "C" void mn_runtime_write(const char* path, const char* data, size_t len) {
    int fd = open(path, O_WRONLY|O_CREAT|O_TRUNC, 0644);
    if (fd >= 0) { write(fd, data, len); close(fd); }
}

extern "C" size_t mn_runtime_exit(int code) {
    exit(code);
    return 0; // never returned
}

extern "C" size_t mn_runtime_print(const char* s) {
    fputs(s, stdout);
    return strlen(s);
}

extern "C" size_t mn_runtime_print_err(const char* s) {
    fputs(s, stderr);
    return strlen(s);
}

extern "C" size_t mn_runtime_argc() {
    // peek from main signature — not available in shim alone; handled by compiler
    return 0;
}

extern "C" size_t mn_runtime_argv(size_t i) { return 0; }
```

## Acceptance verdict

All runtime services must pass: memory allocator, file read/write, CLI args, exit code, console print, byte buffers. These are implemented as a C shim, not as Rust dependencies. The shim is the **only** non-.mn dependency after Stage 1; it must be audited and minimal.
