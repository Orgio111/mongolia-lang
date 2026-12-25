# Mongolia Language (`.mn`) v1.0.0 — Agent & Contributor Skill Guide

## Bilingual Syntax Rules
- One canonical token and semantic path serves English and Mongolian Cyrillic (NFC-normalized).
- Core keyword pairs: `fn`/`функц`, `let`/`хувьсагч`, `mut`/`өөрчлөгдөх`, `const`/`тогтмол`, `if`/`хэрэв`, `else`/`үгүйбол`, `loop`/`давтах`, `while`/`зуур`, `for`/`бүр`, `in`/`дотор`, `return`/`буцаах`, `break`/`зогсох`, `continue`/`үргэлжлэх`, `struct`/`бүтэц`, `enum`/`тоочилт`, `trait`/`шинж`, `impl`/`хэрэгжүүлэх`, `import`/`импорт`, `module`/`модуль`, `as`/`гэж`, `pub`/`нийтийн`, `move`/`шилжүүлэх`, `print`/`хэвлэх`, `Tensor`/`Тензор`, `grad`/`уламжлал`.
- Numeric/value types: `i8..i64`/`бүхэл8..бүхэл64`, `u8..u64`/`бүхэл8у..бүхэл64у`, `f16`/`f32`/`f64`/`bf16`, `bool`/`логик`, `string`/`мөр`.
- `std/core.mn` and `std/math.mn` must remain MNBC v8 compatible (no `>`, `while`, or v9+ builtins).
- Strings concatenate via `std::collections::append` on `Vec<u8>` + `std::string::from_bytes`.

## Compiler & Runtime Commands
- `mn run FILE [--backend interpreter|vm|jit|cuda|webgpu] [--jit] [--lang en|mn]`
- `mn build FILE [--emit=hir|ssa|tir|llvm|mlir] [--release] [--static-lib|--shared-lib] [-g] [--link-lib L] [--link-dir D] [-o OUT]`
- `mn check FILE [--lang en|mn]` | `mn test DIR` | `mn fmt FILE [--check|--to-mn|--to-en]`
- `mn lint FILE_OR_DIR [--json]` | `mn doc FILE_OR_DIR [--format md|html] [-o OUT]`
- `mn bench [FILE] [--iters N] [--json]` | `mn profile FILE [--json]`
- `mn pkg init|add|remove|update|build [--workspace]|publish --local DIR [--sign KEY]|verify [--pubkey PUB]`
- `mn ai train-demo [--steps N] | bitnet-bench | ddp-verify | hardware [--json] | devices | inspect MODEL.mn`
- `mn bindgen FILE [--c|--wit|--wasm|--python|--rust|--all] [-o OUT_DIR]`
- `mn release keygen [--out PREFIX] | sign FILE --key K | verify FILE --sig S --pubkey P | sbom [--format spdx|cyclonedx|slsa]`
- `mn self-update NEW_BINARY [--dest PATH]`

## Workspace Contracts
- New crates (`mn-ir`, `mn-gpu`, `mn-ai`, `mn-pkg`) have **zero external crates.io dependencies**.
- `std::crypto` builtins (IDs `89..=94`) are tagged MNBC v18 and must pass both AST interpreter and bytecode VM.
- Keep `release/SBOM.spdx.json` synchronized via `python3 scripts/release/inventory.py` and verified by `python3 scripts/release/check_sbom.py`.
