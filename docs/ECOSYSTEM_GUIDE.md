# Mongolia v1.0.0 Ecosystem Guide

## 1. Package Manager (`mn pkg`)
`mn-pkg` manages `mn.toml`, deterministic `mn.lock` (SHA-256 content hashes), SemVer (`^`, `~`, `>=`, `=`), `[workspace]`, path deps, local git deps, and offline registries with RFC 8032 Ed25519 signing:

```bash
mn pkg init my-app --name my-app
mn pkg publish --dir my-lib --local ./registry --sign release.key
mn pkg add my-lib --dir my-app --version "^0.1.0" --registry ./registry
mn pkg update --dir my-app
mn pkg verify --dir my-app --pubkey release.pub
mn pkg build --dir my-app
```

## 2. Standard Library & Pure-Rust Cryptography
New v1.0 bilingual modules: `std::crypto`, `std::collections::ring`, `std::utf8`, `std::path`, `std::thread`, `std::channel`, `std::test`, `std::ai::{lora,bitnet,kv_cache}`.

```mn
import std::crypto as c;
fn main() {
    print(c::hash_sha256("abc"));
}
```

## 3. IDE, LSP, DAP & DWARF Debugging
- `mn-lsp`: real-time diagnostics, exact tensor-shape hover, `documentSymbol`, go-to-definition, formatting, and bilingual EN/MN completion.
- `mn-dap`: Debug Adapter Protocol stdio server supporting breakpoints, step, next, continue, stack traces, and local variable inspection.
- DWARF `.debug_line`: `mn build app.mn --release -g -o app`.
- VS Code scaffold: `editors/vscode/`.

## 4. Bidirectional C ABI / FFI & Polyglot Bindgen
- Generate C99 headers (with `#[repr(C)]` structs and `mn_slice_u8_t`/`mn_slice_i64_t`), `.wit`, `.wasm`, Python `ctypes`, and Rust bindings via `mn bindgen file.mn --all -o out/`.
- Compile `.mn` to `.so` with `mn build lib.mn --release --shared-lib -o libmn.so` or link C libraries via `--link-dir DIR --link-lib NAME`.

## 5. SDK Tools & Signed Supply Chain
- `mn lint FILE_OR_DIR [--json]`
- `mn doc FILE_OR_DIR [--format md|html] [-o OUT]`
- `mn bench [FILE] [--iters N] [--json]`
- `mn profile FILE [--json]`
- `mn release keygen --out PREFIX`
- `mn release sign FILE --key PREFIX.key --out FILE.sig`
- `mn release verify FILE --sig FILE.sig --pubkey PREFIX.pub`
- `mn release sbom --format spdx|cyclonedx|slsa -o OUT`
