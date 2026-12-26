# SELF-HOSTED BOOTSTRAP LANGUAGE PROFILE (U01 — MBP-2)

This document defines the exact `.mn` language profile implemented by the self-hosted compiler (`selfhost/src/*.mn`) and required to compile itself cleanly across Stage 0, Stage 1, Stage 2, and Stage 3.

## 1. Compiler-Self-Hosting Subset (`selfhost/src/*.mn`)
- Modules & visibility: `module <name>;`, `import <path> as <alias>;`, `pub fn`.
- Primitive types: `i64`, `f64`, `bool`, `string`, unit (`()`).
- Collections & error types: `Vec<i64>`, `Vec<u8>`, `Map<i64, i64>`, `Map<string, i64>`, `Set<i64>`, `Option<i64>`, `Result<i64, i64>`.
- Statements: `let`, `let mut`, assignment `x = expr;`, `if` / `else if` / `else`, `while`, `return [expr];`, `print(expr);`, expression statements.
- Expressions: integer/boolean/string literals, unary `-`/`!`, binary `+ - * / < <= > >= == != && ||`, calls, `std::collections::{vector, byte_vec, bytes, push, set_at, append, slice, get, len, map, str_map, put, lookup, set, insert, contains}`, `std::error::{some, none, ok, err, unwrap_or, is_some, is_ok, recover, code}`, `std::string::{bytes, chars, byte_at, from_bytes}`, `std::io::{read_file, write_file}`, `std::fs::{exists, remove, mkdir}`, `std::process::{args, exit}`, `std::time::{monotonic_ns, unix_ms}`, `std::random::entropy_i64`.

## 2. Extended User Language Features Also Supported by `selfhost`
- Dual-script Mongolian Cyrillic & English keywords (canonicalized identically in `unicode.mn`).
- Full UTF-8 decoding with overlong/surrogate rejection (`E_UTF8`), XID identifier classes (including Mongolian `Ө`, `ө`, `Ү`, `ү`), NFC canonical composition, mixed-script rejection (`E_SCRIPT`), and confusable homoglyph detection (`E_CONFUSABLE`).
- Control flow: `loop`, `for x in seq`, `break`, `continue`, `let x = expr?;`.
- Nominal types: `struct Name<T> { ... }`, `enum Name<T> { V1(T), V2(T) }`, field access `x.field`, exhaustive `match` (`E_EXHAUSTIVE`).
- Generics: `fn name<T>(...)` monomorphized over scalar types (`i64`, `f64`, `bool`, `string`).
- Bounded immutable `move x` with use-after-move rejection (`E_MOVE`).
- IEEE-754 `f64` literals/arithmetic, casts (`i64(x)`, `f64(x)`), and rank-2 `Tensor<f64, [R, C]>` literals, static shape checking (`E_SHAPE`), `+`, `-`, `*`, `@` matmul, `rows`, `cols`, `sum`, `transpose`.

## 3. Memory Model & Safety Semantics
- Pure Linux x86-64/AArch64 direct syscall `mmap` bump arena with automatic chunk growth (64 MiB initial chunk, grows seamlessly on demand).
- Contiguous slice header `[len: i64, cap: i64, data_ptr: i64]` pointing to `[high_water: i64, raw...]` for `Vec<i64>` and `Vec<u8>`: preserves 100% immutable value semantics on aliases while delivering O(1) amortized `push` across function calls.
- Checked 64-bit signed integer arithmetic (`E_OVERFLOW` on add/sub/mul overflow and `i64::MIN / -1`; `E_DIV_ZERO` on division by zero).
- Bounds-checked indexing (`E_INDEX` on out-of-bounds `set_at`/`slice`, `None` on out-of-bounds `get`/`byte_at`).
- Uniform error traps print `Error[E_CODE]` to `stderr` and exit with code 1.
