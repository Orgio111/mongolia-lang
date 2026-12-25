# Bootstrap `.mn` modules (historical S02 MBP-1 subset)

> **Note (v1.0):** These files are the **historical S02 expression-subset demos**
> qualified by `crates/mn-core/tests/s02.rs`. The **full zero-libc self-hosted
> Mongolia compiler** lives under `selfhost/src/` (`main.mn`, `lexer.mn`,
> `parser.mn`, `sema.mn`, `mir_ssa.mn`, `opt.mn`, `bytecode.mn`, `mnvm.mn`,
> `codegen_x86_64.mn`, `codegen_aarch64.mn`, `codegen_wasm.mn`, `elf_linker.mn`,
> `runtime_native.mn`, `tools.mn`, `unicode.mn`, `arena.mn`).
> The isolated Stage-0 Rust seed compiler contract lives in `bootstrap/rust/`.

Below is the original S02 historical documentation:


## Modules

| File | Entry point | Input | Output |
|---|---|---|---|
| `lexer.mn` | `lex(src: Vec<u8>)` | source bytes | encoded token stream `Vec<i64>` |
| `parser.mn` | `parse_rpn(t: Vec<i64>)` | encoded tokens | RPN `Vec<i64>`, or `[-1]` on parse error |
| `checker.mn` | `declare` / `lookup_ty` / `count` | `Map<string,i64>` | symbol-table demo (name -> type code) |
| `vm.mn` | `run_rpn(prog: Vec<i64>)` | RPN | stack `Vec<i64>`, or `[-999999]` on malformed program / division by zero |
| `c_emit.mn` | `emit_c(prog: Vec<i64>)` | RPN | C source bytes (`Vec<u8>`); malformed RPN emits `return -999999;` |

Encoded token stream (lexer output, parser input): repeated records
`[kind, span_start, span_end, payload_len, payload_bytes...]` with kinds
`0=Word 1=Number 2=Str(decoded) 3=Symbol(byte) 4=Arrow 5=Eof 6=Error`.
An error record (kind 6) is terminal: the stream stops, no EOF follows.

RPN (parser output, VM/C-emitter input): literals `>= 0` push their value;
operators are negative: `-1` add, `-2` sub, `-3` mul, `-4` div,
`-5` neg, `-6` not, `-10` lt, `-11` le, `-12` gt, `-13` ge, `-14` eq,
`-15` ne, `-16` and, `-17` or. Booleans are `1`/`0`.

## What is implemented (verified by `crates/mn-core/tests/s02.rs`)

- `self_hosted_lexer_matches_rust`: `.mn` lexer output equals the Rust
  `lex()` encoding on the ASCII corpus (words, numbers, strings with
  escapes, `->`, symbols, comments, empty input).
- `self_hosted_lexer_error_cases`: bad number (`1.`), unterminated string,
  bad escape, unexpected character each yield one terminal error record.
- `bootstrap_rpn_vm_pipeline`: lexer -> parser -> VM round-trips
  expressions (`1 + 2 * 3`, parentheses, comparisons with `&&`, unary
  minus) with exact RPN and result; parse error and division by zero
  yield the documented sentinels.
- `bootstrap_symbol_table_demo`: `Map<string,i64>` insert/lookup/count
  with sorted-key printing.
- `bootstrap_c_emitter_compiles_and_matches_vm`: emitted C compiles with
  `cc -std=c11` and prints the same value as the VM.

## Divergences from the Rust compiler (documented, bounded)

- Identifiers: ASCII letters/digits/underscore; bytes `>= 128` count as
  identifier-continue. The Rust lexer additionally applies NFC
  normalization, XID classes, mixed-script and confusable checks.
- No block comments in `.mn` lexer (Rust supports nested `/* */`).
- String escapes: only `\n \r \t \" \\` (same set as Rust).
- Parser subset: numeric literals only (no variables, calls, or function
  declarations), one comparison per level (non-associative), parentheses.
- VM: no calls, frames, or composite values; division by zero and stack
  underflow yield `[-999999]` instead of typed Rust errors
  (`E_DIV0` / invalid-image). `run_rpn` returns the whole stack, which
  must contain exactly one value.
- C emitter: emits `long v0..v9` locals (stack depth <= 10); deeper
  programs take the `return -999999;` path. Output is a bootstrap
  scratch backend, not the production native backend.
- `checker.mn` is a symbol-table demo over the expression subset, not a
  type checker: there is no HIR/MIR lowering in `.mn` yet.

## Not implemented (S02 remaining)

- Full parser to AST, semantic analysis, HIR/MIR in `.mn` (S02-9/S02-10).
- MNBC-compatible bytecode compiler + VM in `.mn` (S02-11); the demo VM
  above executes RPN only.
- Linking `bootstrap/runtime/mn_runtime.c` into `.mn` execution
  (file/argv/exit builtins) (S02-6/S02-7 are standalone C only).
- Stage 1 build with the Rust compiler, Stage 2 rebuild, Rust-free
  independence test (S02-13/S02-14): **NOT_EXECUTED / BLOCKED** on the
  items above.
