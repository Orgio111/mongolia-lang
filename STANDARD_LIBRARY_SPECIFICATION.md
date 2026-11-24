# Host standard library · 0.2.0-dev.3

Import a module with `import std::math;`, then call `math::square(4)`. The root namespace std is compiler-owned. The same function names work after Mongolian imports and with Unicode aliases.

| Module | Implemented public surface | Implementation and cost |
|---|---|---|
| core | identity<T>(value), assert(bool) | Mongolia identity specializes four scalar types. The assertion primitive traps with E_ASSERT on false. |
| math | square(i64 or f64) | Mongolia trait, separate scalar implementations, checked integer multiplication or IEEE floating multiplication. |
| tensor | zeros2, ones2, identity2, transpose, sum, rows, cols | Fixed constructors are Mongolia source; native CPU operations share one implementation between engines. Copy and reduction visit M×N elements. Dimensions use constant time after argument evaluation. |
| collections | vector(array), push(vector,n), get(sequence,index), len(collection), range(n), sum(sequence), map(), put(map,k,v), lookup(map,k), set(), insert(set,k), contains(set,k) | Integer elements, keys and values. Persistent updates copy O(n) values. Map/set lookup uses binary search. Reads of collections share immutable storage. Index lookup returns Option. |
| string | chars(s), bytes(s) | Unicode scalar count in O(UTF-8 bytes); byte count in O(1) after argument evaluation. These count different things for Mongolian text. |
| error | some, none, is_some, unwrap_or, ok, err, is_ok, recover, code, checked_div | Integer payloads. checked_div returns error 1 on zero divisor or 2 on signed division overflow. code returns Some(code) only for Err. |
| io, fs, path, time, random, convert | Planned modules | Output is currently the print statement and numeric conversions use scalar cast syntax. File access is a compiler-project operation. |

Operations run on the host. Evaluation of a variable can separately charge for a string or tensor copy. The current API is development-versioned. Library changes must include source/API, verifier, runtime and bilingual conformance cases. No third-party native numerical libraries ship in this subset.

Phase 15 embeds std::nn. NEURAL_NETWORK_API.md describes its dense, square, squared_error and mlp functions, argument order, AD behavior and fixed tensor shape.
