# CPU runtime and trap boundary

| ABI symbol | Arguments and effects |
| --- | --- |
| mn_native_run_v1 | Takes a borrowed writable array of three int64_t values, clears it, runs generated code synchronously and returns `MN_NATIVE_OK` (0), `MN_NATIVE_TRAP` (1), or `MN_NATIVE_ABI_ERROR` (2) for null/nested invocation. |
| mn_entry | Generated void(void) wrapper. Internal fN functions may exchange vectors directly; vector calling conventions stay inside the generated object. |
| mn_i, mn_f, mn_mark | Append an i64, Rust-debug-formatted f64 or fixed punctuation/boolean token to the current thread's output buffer. Allocation uses try_reserve. Only successful execution publishes stdout. |
| mn_fail | A nonreturning C call stores a tag and a half-open UTF-8 byte span into the live trap record. Tag 1 is integer division by zero, 2 arithmetic overflow and 3 negation overflow. Recovery returns to the C adapter, then normally to Rust. |
| mn_matmul_v1 | Borrows two input buffers and one disjoint writable output buffer; receives rows, inner dimension and columns as i64. All backing storage is allocated by the generated caller, lives through the call and contains at most 16 f64 elements plus target padding. The C kernel accumulates in increasing inner index, starting from positive zero. |

On return, Rust takes ownership of the accumulated string and resets its thread-local slot. A trap discards all prior output. Display uses compile-time source mapping and the chosen diagnostic language; offsets for imported modules resolve before linking. A source trap exits 1; output failure exits 2. The launcher runs one top-level invocation. Source text and diagnostic excerpts may be visible in the executable.

The generated module and embedded runtime are trusted as one build product. Runtime symbols assume compiler-validated pointers, dimensions and calls. The only unsafe Rust operation in the launcher passes a live three-element array to the C bridge. C setjmp/longjmp crosses generated frames with no destructors and never crosses a Rust callback. The runtime holds no tensor pointers after a kernel returns. The C11 and C++ consumer fixtures verify the private status and trap contract. General-purpose embedding, nested calls and concurrent callbacks are outside ABI 1.
