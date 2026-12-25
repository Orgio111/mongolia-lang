# Architecture RFC: Mongolia (`.mn`) Universal Language

**Branch:** `feat/universal-mn-overnight`  
**Base version:** `0.4.0-dev.3` (`Cargo.toml`)  
**Status:** Active Implementation (Stages 0–5)

## 1. Vision
Evolve Mongolia (`.mn`) into a **universal, bilingual (Mongolian Cyrillic + English), polyglot-native, safe, and AI-native programming language** suitable for systems programming, CLI tools, Web/Wasm components, distributed backends, tile kernels, and differentiable AI computation—without breaking existing `0.4.0-dev.3` source programs or `MNBC 1..=17` bytecode compatibility.

## 2. Modular Workspace Architecture
All new workspace crates are `#![forbid(unsafe_code)]`, zero-external-dependency (relying solely on `mn-core` + Rust `std`):

- **`crates/mn-core`**: Dual-script lexer (`|>` pipe, hex/binary literals, contextual MN/EN keywords), lossless bidirectional formatter (`mn fmt --to-mn / --to-en`), exhaustive `Option`/`Result` match, `BitSlice` (`match_bits` / `бит_тааруулах`), `comptime` evaluator, explicit `Allocator` & memory placements (`@stack`, `@arena`, `@heap`, `@gpu`, `@ram`), quantized/SIMD types (`f8_e4m3`, `i4`, `trit`, `SIMD[f64, N]`), block-level `kernel` tile lowering IR, AD decorators (`@grad`, `@no_grad`, `@checkpoint`, `@freeze`), structured concurrency (`Channel[i64]`, `spawn`/`ажил`), BAML-style `std::ai::structured`, JSON diagnostics (`render_json`), **MNBC 18** encoder/decoder preserving full **MNBC 1..=17** reader compatibility.
- **`crates/mn-verify`**: Lightweight Rattle-style static formal verifier using sound `i128` interval abstract interpretation for `requires`/`ensures` (`шаардана`/`батална`) contracts, division-by-zero proofs, `i64` overflow proofs, call-site precondition checks, and proven array bounds-check elimination.
- **`crates/mn-ffi`**: Universal polyglot interop & `mn bindgen` crate generating C/C++ headers (`.h`) + lowered C99 numeric implementations (`_abi.c`), Wasm Component Model interfaces (`.wit`), ESM JS bindings (`.mjs`), real pure-Rust binary `.wasm` modules, Python `ctypes` wrappers (`.py`) + bounded subprocess host bridge, and Rust `extern "C"` wrappers (`_bindings.rs`).
- **`crates/mn-cache`**: Unison-style content-addressed cache using pure-Rust FIPS 180-4 SHA-256 over canonical script-independent HIR (`hir_dump()`), storing verified MNBC artifacts atomically under `.mn-cache/objects/<sha256>` with read-time tamper detection.
- **`crates/mn-cli`**: Extended `mn` CLI exposing `--error-format=json`, `mn fmt --to-mn|--to-en|--stdout`, `mn verify-contracts`, `mn bindgen`, `mn build --cache`, `mn cache`, and `mn kernel-ir`.

## 3. Canonical Bilingual Semantics
English and Mongolian Cyrillic tokens normalize via NFC and map to the **exact same canonical token, AST, HIR, SHA-256 content hash, and MNBC bytecode**. Mixed Latin/Cyrillic identifiers remain strictly rejected (`E_SCRIPT`), and confusable skeletons remain rejected (`E_CONFUSABLE`).

## 4. Dual-Interpreter Parity
Every new runtime primitive (`BitSlice`, `Allocator`, `f8_e4m3`/`i4`/`trit`, `SIMD[f64, N]`, `Channel[i64]`, `spawn`, `std::json`, `std::ai::structured`) shares `engine::builtins::apply_on` / `values` and is tested on **both** the reference AST interpreter (`--backend interpreter`) and the verified bytecode VM (`--backend vm`).
