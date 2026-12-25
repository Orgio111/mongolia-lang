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

## D-008: Strict Stage-0 Rust Isolation & Cargo-Free `self-update`
- **Decision:** Isolate the Rust workspace compiler strictly under the Stage-0 bootstrap contract (`bootstrap/rust/` + `scripts/build_stage0.sh`) while advancing the zero-libc self-hosted `.mn` compiler (`selfhost/src/`) with native `mn self-update <NEW_BINARY> [--dest <PATH>]` validating `\x7fELF` before replacing the executable (unlinking first on POSIX to avoid `ETXTBSY`).
- **Rationale:** Guarantees that Stage-2 and Stage-3 self-compilation, user installations, program builds, and upgrades require zero `cargo` or `rustc` presence.

## D-009: Zero External Crates.io Dependencies for v1.0 Crates
- **Decision:** All new v1.0 workspace crates (`mn-ir`, `mn-gpu`, `mn-ai`, `mn-pkg`) depend strictly on Rust `std` and local workspace path crates (`mn-core`, `mn-verify`, `mn-ffi`, `mn-cache`). Low-level OS/ISA operations (`mmap`/`mprotect`, `dlopen`, SIMD intrinsics) stay confined to audited `#[allow(unsafe_code)]` submodules while pure logic crates enforce `#![forbid(unsafe_code)]`.
- **Rationale:** Keeps `Cargo.lock` 100% offline-reproducible (`--offline`), satisfies the existing SPDX dependency inventory policy without new external supply-chain risk, and speeds up builds dramatically.

## D-010: v1.0.0 Release Freeze, Offline Root SBOM & Pure-Rust Ed25519 Signing
- **Decision:** Freeze `mongolia-lang` `1.0.0` (Edition `2026`) with `mn-core::crypto` (FIPS 180-4 SHA-256/512, RFC 2104 HMAC-SHA256, RFC 8032 Ed25519) as the built-in package and release signer/verifier. Add `--root-only` to `scripts/release/inventory.py` so offline environments without the `fuzz/` `libfuzzer-sys` cache can regenerate and verify `release/SBOM.spdx.json` strictly from root `Cargo.lock`.
- **Rationale:** Eliminates external `minisign`/`cosign` hard dependencies while supporting optional external hooks, preserves byte-for-byte deterministic release archives under `SOURCE_DATE_EPOCH=1700000000`, and passes `check_sbom.py` 100% offline.


