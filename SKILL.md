# SKILL: Writing Valid Mongolia (`.mn`) Universal Language Programs

This guide enables AI coding agents to write, verify, format, bind, cache, and run bilingual Mongolia (`.mn`) programs accurately.

## Core Lexical Rules
- UTF-8 source, NFC-normalized identifiers; NEVER mix Latin and Cyrillic inside a single identifier (`E_SCRIPT`), and avoid cross-script confusable skeletons (`E_CONFUSABLE`).
- English and Mongolian Cyrillic keywords map to the exact same canonical tokens, AST, span-free HIR SHA-256 content hash, and MNBC bytecode.
- Convert scripts losslessly (preserving comments, strings, identifiers, and layout) with `mn fmt FILE --to-mn --stdout` or `mn fmt FILE --to-en --stdout`.
- Machine-readable diagnostics: pass `--error-format=json` to `mn check`, `mn run`, `mn fmt`, or `mn verify-contracts`.
- Numeric literals support decimal, `0x` hex, and `0b` binary integers.

## Key Bilingual Syntax
| English | Mongolian | Purpose |
|---------|-----------|---------|
| `fn` | `функц` | Function declaration |
| `let` / `let mut` | `хувьсагч` / `хувьсагч өөрчлөгдөх` | Immutable / mutable binding |
| `return` | `буцаах` | Return |
| `print` | `хэвлэх` (alias `хэвлэ`) | Print line |
| `if` / `else` | `хэрэв` / `үгүйбол` | Branch |
| `for` / `in` / `while` | `бүр` / `дотор` / `зуур` | Loops |
| `import` / `as` | `импорт` / `гэж` | Module or foreign import (`"py:..."`, `"rust:..."`, `"c:..."`) |
| `|>` | `|>` | Left-to-right SOV pipe operator (`x |> f() |> print()`) |
| `match` | `тохируулах` | Exhaustive `Option`/`Result`/enum match |
| `match_bits` | `бит_тааруулах` | Binary `BitSlice` pattern matching (`<<0xCA:8, ver:4, flags:4, rest:bytes>>`) |
| `BitSlice` | `БитЗүсмэл` | Alias for `Vec<u8>` byte slices |
| `Result` / `Option` | `ҮрДүн` / `Сонголт` | Safe sum types (`Ok`/`Ок`, `Err`/`Алдаа`, `Some`/`Байгаа`, `None`/`Хоосон`) |
| `comptime` | `компиляцийн` | `comptime let`, `comptime fn`, `comptime { expr }`, and const `Tensor`/`Array` dimensions |
| `Allocator` | `Хуваарилагч` | Explicit allocator handle (`std::mem::{stack,arena,heap,gpu,ram,alloc_vec}`) |
| `@stack`/`@arena`/`@heap`/`@gpu`/`@ram` | `@стек`/`@арена`/`@овоолго`/`@гпу`/`@рам` | Static memory placement annotations (`E_ALLOCATOR`) |
| `requires` / `ensures` | `шаардана` / `батална` | Static formal contracts (`mn-verify`, `result`/`үрдүн`) |
| `extern "C"` | `гадаад "C"` | C/C++/Wasm/WIT/Python/Rust ABI export or declaration |
| `kernel` / `@tile(M, N)` | `цөм` / `@хавтан(M, N)` | Block/tile kernel definition lowered to CPU SIMD + WGSL IR |
| `@grad` / `@no_grad` / `@checkpoint` / `@freeze` | `@уламжлал` / `@уламжлалгүй` / `@цэг_хадгалах` / `@царцаах` | Autodiff decorators and `@freeze(expr)` stop-gradient |
| `Channel[i64]` / `spawn` | `Суваг[бүхэл64]` / `ажил` | Structured concurrency (`std::sync::{channel,send,recv,close}`) |
| `SIMD[f64, N]` | `СИМД[бодит64, N]` | Fixed-lane SIMD vectors (`N` in `{2, 4, 8, 16}`, `std::simd`) |
| `f8_e4m3` / `i4` / `trit` | `бодит8` / `бүхэл4` / `трит` | Quantized scalar types |

## Standard Library Modules Added
- `std::bits`: `extract(bytes, bit_off, width)`, `slice_from(bytes, byte_off)`
- `std::mem`: `stack()`, `arena()`, `heap()`, `gpu()`, `ram()`, `alloc_vec(alloc, len)`
- `std::simd`: `splat4(x)`, `vec4(a, b, c, d)`, `dot(a, b)`, `sum(a)`, `fma(a, b, c)`
- `std::sync`: `channel()`, `send(ch, val)`, `recv(ch)`, `close(ch)`
- `std::json`: `validate(s)`, `get_i64(s, key)`, `get_str(s, key)`
- `std::ai` / `std::ai::structured` / `std::ai::baml`: `render_prompt`, `validate_json`, `extract_int`, `extract_text`, `verify_tool_call`

## Verified CLI Commands
```bash
mn run FILE --backend interpreter|vm|jit [--jit] [--lang en|mn]
mn check FILE [--error-format=json] [--lang en|mn]
mn fmt FILE [--to-mn|--to-en] [--check] [--stdout]
mn verify-contracts FILE [--error-format=json] [--lang en|mn]
mn bindgen FILE [--c|--wit|--wasm|--python|--rust|--all] [-o OUT_DIR]
mn build FILE --cache
mn cache hash FILE | status [DIR] | clear [DIR]
mn kernel-ir FILE
mn ai train|eval|infer|quantize|distill|bench|hardware|devices|inspect
mn pkg init|add|remove|update|lock|tree|verify|audit|keygen|sign|verify-sig
mn lint FILE_OR_DIR [--format=text|json] [--deny-warnings]
mn doc FILE_OR_DIR [--format=md|html] [-o OUT_DIR]
mn lsp [--stdio]
mn debug --dap | FILE
mn bench FILE [--runs N] [--warmup N] [--backend interpreter|vm|jit] [--format=text|json|md]
mn sbom [--verify] [--output PATH] [--cyclonedx PATH]
mn repl
```

## Runnable Bilingual Examples
See `examples/universal/`:
- `01_cli_bitslice_{en,mn}.mn` — SOV pipe, hex literals, `match_bits`, `Result`
- `02_contracts_{en,mn}.mn` — `comptime`, `@stack`, `std::mem`, `requires`/`ensures`, bounds-check elimination
- `03_polyglot_ffi_{en,mn}.mn` — `import "py:math"`, `extern "C"` exports for `mn bindgen --all`
- `04_concurrency_{en,mn}.mn` — `Channel[i64]` + `spawn`
- `05_ai_compute_{en,mn}.mn` — `f8_e4m3`/`i4`/`trit`, `SIMD`, `@tile kernel`, `@grad`/`@freeze`, `std::ai::structured`
