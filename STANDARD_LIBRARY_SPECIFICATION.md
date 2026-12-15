# Host standard library · 0.4.0-dev.3

**C06-R1 status:** bounded contract accepted; generic portable library remains incomplete.

Import a module with `import std::math;`, then call `math::square(4)`. The root namespace `std` is compiler-owned and embedded by the frontend, not loaded from a package registry. The same supported operations use one semantic path after English or Mongolian imports. C06-R1 verifies reference, optimized MNVM, unoptimized MNVM and MNBC round-trip parity.

| Module | Implemented public surface | Implementation and cost |
|---|---|---|
| core | `identity<T>(value)`, `assert(bool)` | `identity` specializes the four admitted scalar types. `assert(true)` returns unit; `assert(false)` returns `E_ASSERT`. |
| math | `square(i64)` and `square(f64)` | Mongolia trait with separate scalar implementations; integer multiplication is checked and floating arithmetic follows the language binary64 contract. |
| tensor | zeros2, ones2, identity2, transpose, sum, rows, cols | Fixed constructors are Mongolia source; native CPU operations share one implementation between engines. Copy and reduction visit M×N elements. Dimensions use constant time after argument evaluation. |
| collections | `vector`, `push`, `get`, `len`, `range`, `sum`, `map`, `put`, `lookup`, `set`, `insert`, `contains` | Integer elements, keys and values only. Persistent updates copy O(n) values; map/set lookup uses binary search; reads share immutable storage; index/map lookup returns `Option`. Collection size is bounded at 4096 entries and fuel accounting remains active. |
| string | `chars(s)`, `bytes(s)`, `byte_at(s, i)` | `chars` counts Unicode scalar values in O(UTF-8 bytes); `bytes` counts UTF-8 bytes in O(1) after argument evaluation. These count different things for Mongolian text and emoji. `byte_at` returns `Option<i64>`: the UTF-8 byte at zero-based byte index `i` (0-255), or `None` for a negative or out-of-range index; it never splits or validates a scalar boundary. Both paths (reference and MNVM/MNBC v12) share this behavior; native/MLIR lowering rejects the operation with `E_MLIR`. |
| error | `some`, `none`, `is_some`, `unwrap_or`, `ok`, `err`, `is_ok`, `recover`, `code`, `checked_div` | Integer payloads. `checked_div` returns error 1 on zero divisor or 2 on signed division overflow. `code` returns `Some(code)` only for `Err`. |
| io, fs, path, time, random, convert | Planned modules | No placeholder APIs are shipped. Output is currently the `print` statement and numeric conversions use scalar cast syntax. File access is a compiler-project operation. |

Operations run on the host. Evaluation of a variable can separately charge for a string or tensor copy. The current API is development-versioned. Library changes must include source/API, verifier, runtime and bilingual conformance cases. C06-R1 covers the documented surface in `crates/mn-core/tests/c06.rs` across reference/MNVM/MNBC paths. No third-party native numerical libraries ship in this subset.

Phase 15 embeds std::nn. NEURAL_NETWORK_API.md describes its dense, square, squared_error and mlp functions, argument order, AD behavior and fixed tensor shape.
