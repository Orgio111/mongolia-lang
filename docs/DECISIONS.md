# Architectural Decisions (`docs/DECISIONS.md`)

## D-001: Zero External Dependencies for New Workspace Crates
- **Decision:** `mn-verify`, `mn-ffi`, and `mn-cache` depend only on `mn-core` and Rust `std`, with `#![forbid(unsafe_code)]`.
- **Rationale:** Guarantees offline builds, stable `Cargo.lock`, fast compilation, and zero supply-chain risk.

## D-002: Contextual vs Reserved Bilingual Keywords
- **Decision:** Keep the existing `reserved()` keyword set strictly backward-compatible. New universal Mongolian/English synonyms (`шаардана`/`requires`, `батална`/`ensures`, `компиляцийн`/`comptime`, `цөм`/`kernel`, `гадаад`/`extern`, `ажил`/`spawn`, `бит_тааруулах`/`match_bits`, `ҮрДүн`/`Result`, `Сонголт`/`Option`, `Суваг`/`Channel`, `Хуваарилагч`/`Allocator`, `СИМД`/`SIMD`, `трит`/`trit`, `бодит8`/`f8_e4m3`, `бүхэл4`/`i4`) map cleanly in `canonical()` and are recognized contextually in parser positions.
- **Rationale:** Prevents breaking any existing user identifiers or regression tests while giving full bilingual parity and lossless `mn fmt --to-mn` / `--to-en` translation.

## D-003: Append-Only `MNBC 18` Bytecode Versioning
- **Decision:** Preserve `MNBC 1..=17` decoding intact. Emit version `18` only when a compiled module uses new universal types (`Allocator`, `F8E4M3`, `I4`, `Trit`, `Simd`, `ChannelI64`), cast opcodes (`54..=56`), or builtins (`58..=78`).
- **Rationale:** Upholds the `AGENTS.md` compatibility invariant while enabling full VM execution of every universal feature.

## D-004: Pure-Rust Interval Abstract Interpretation (`mn-verify`)
- **Decision:** Implement `i128` interval arithmetic + relational predicate refinement instead of linking an external SMT solver (e.g., Z3).
- **Rationale:** Fast, deterministic, zero-dependency static verification for division-by-zero, overflow, `requires`/`ensures` contracts, and array bounds-check elimination.

## D-005: Pure-Rust Binary `.wasm` Emitter & Native `gcc`/`node`/`python3` Interop Testing
- **Decision:** Lower pure numeric exported `extern "C"` functions directly into C99 (`_abi.c`), Wasm binary (`\0asm\x01\0\0\0`), WIT (`.wit`), ESM JS (`.mjs`), Python `ctypes` (`.py`), and Rust FFI (`_bindings.rs`).
- **Rationale:** Requires no LLVM/wasm-tools build from source while producing genuinely runnable native C binaries, shared libraries callable from Python, and Wasm modules executed by Node.js.

## D-006: Pure-Rust FIPS 180-4 SHA-256 Content-Addressed Cache (`mn-cache`)
- **Decision:** Hash canonical `CheckedProgram::hir_dump()` so English and Mongolian source translations share the exact same cache object key.
- **Rationale:** Unison-style script-independent caching with atomic disk writes and read-time integrity verification.

## D-007: Structured Concurrency Semantics
- **Decision:** `spawn { ... }` / `ажил { ... }` runs structured child work that completes before leaving the enclosing scope, and `Channel[i64]` wraps `Arc<(Mutex<VecDeque<i64>>, Condvar, AtomicBool)>`.
- **Rationale:** Prevents orphan threads and guarantees deterministic, leak-free behavior across both interpreter and bytecode VM.
