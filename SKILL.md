# SKILL: Writing Valid Mongolia (`.mn`) Universal Language Programs

This guide enables AI coding agents to write, verify, format, and bind bilingual Mongolia (`.mn`) programs accurately.

## Core Lexical Rules
- UTF-8 source, NFC-normalized identifiers; NEVER mix Latin and Cyrillic inside a single identifier (`E_SCRIPT`).
- English and Mongolian keywords map to the exact same canonical AST and HIR hash.
- Convert scripts losslessly with `mn fmt FILE --to-mn` or `mn fmt FILE --to-en`.
- Machine-readable diagnostics: pass `--error-format=json` to `mn check`, `mn run`, or `mn verify-contracts`.

## Key Bilingual Syntax
| English | Mongolian | Purpose |
|---------|-----------|---------|
| `fn` | `функц` | Function declaration |
| `let` / `let mut` | `хувьсагч` / `хувьсагч өөрчлөгдөх` | Immutable / mutable binding |
| `return` | `буцаах` | Return |
| `print` | `хэвлэх` (alias `хэвлэ`) | Print line |
| `if` / `else` | `хэрэв` / `үгүйбол` | Branch |
| `for` / `in` / `while` | `бүр` / `дотор` / `зуур` | Loops |
| `match` | `тохируулах` | Exhaustive `Option`/`Result`/enum match |
| `match_bits` | `бит_тааруулах` | Binary `BitSlice` pattern matching |
| `Result` / `Option` | `ҮрДүн` / `Сонголт` | Safe sum types (`Ok`/`Ок`, `Err`/`Алдаа`, `Some`/`Байгаа`, `None`/`Хоосон`) |
| `requires` / `ensures` | `шаардана` / `батална` | Static formal contracts (`mn-verify`) |
| `comptime` | `компиляцийн` | Compile-time constant evaluation |
| `extern "C"` | `гадаад "C"` | C/Wasm/Python/Rust polyglot ABI |
| `kernel` | `цөм` | Block/tile kernel definition |
| `Channel` / `spawn` | `Суваг` / `ажил` | Structured concurrency |
| `SIMD` | `СИМД` | Vector SIMD type |
| `f8_e4m3` / `i4` / `trit` | `бодит8` / `бүхэл4` / `трит` | Quantized scalar types |

## Common CLI Commands
*(Updated at Stage 5 once every subcommand is finalized and tested.)*
```bash
mn run FILE --backend interpreter|vm [--lang en|mn]
mn check FILE --error-format=json [--lang en|mn]
mn fmt FILE [--to-mn|--to-en] [--check] [--stdout]
mn verify-contracts FILE [--error-format=json]
mn bindgen FILE --all -o OUT_DIR
mn build FILE --cache
mn kernel-ir FILE
```
