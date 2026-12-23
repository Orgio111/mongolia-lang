# AUTONOMOUS DEPENDENCY MATRIX (U00 Full Repository Audit)

## 1. Workspace Crates (`Cargo.toml`, version `0.4.0-dev.3`, edition 2021)

| Crate | Path | Role | External Rust Dependencies | Foreign / System Dependencies |
|---|---|---|---|---|
| `mn-core` | `crates/mn-core` | Frontend, checker, HIR, MIR, MNBC v1..17 codec, AST interpreter, VM, autodiff, SIMD, model format | `unicode-ident =1.0.22`, `unicode-normalization =0.1.24`, `unicode-script =0.5.8`, `bytemuck 1` | Optional `mlir` feature; optional CUDA/WebGPU worker subprocess IPC |
| `mn-cli` | `crates/mn-cli` | `mn` CLI (`#![forbid(unsafe_code)]`) | `mn-core` | Optional `mlir` + Linux AOT (`native/bridge.c`, `mlir-opt-19`, `mlir-translate-19`, `opt-19`, `llc-19`, `cc`, `rustc 1.100.0`) |
| `mn-train` | `crates/mn-train` | Local model training / scheduler / quantization CLI (`publish = false`) | `mn-core` | Optional CUDA worker subprocess |
| `mn-lsp` | `crates/mn-lsp` | Language server & `mn-debug` | `mn-core`, `crossbeam-channel =0.5.17`, `serde_json =1.0.157`, `lsp-server =0.7.9` | None |
| `mn-backend-openvino` | `crates/mn-backend-openvino` | Optional OpenVINO inference bridge (`sdk` feature) | None | `bridge.c` (515 LOC), `build.rs`, OpenVINO C SDK |

Total locked packages in `Cargo.lock`: **25** (5 workspace crates + 20 external/transitive crates: `bytemuck`, `bytemuck_derive`, `crossbeam-channel`, `crossbeam-utils`, `itoa`, `log`, `lsp-server`, `memchr`, `proc-macro2`, `quote`, `serde`, `serde_core`, `serde_derive`, `serde_json`, `syn`, `tinyvec`, `unicode-ident`, `unicode-normalization`, `unicode-script`, `zmij`).

## 2. Foreign-Language Source Files

| Language | Files | Role in Production Today | Elimination Path (U10–U19) |
|---|---|---|---|
| Rust | `crates/**/*.rs` (~31k LOC total across workspace incl. `mn-train`, `mn-lsp`, `mn-backend-openvino`) | Stage 0 compiler, VM, CLI, LSP, trainer | Replaced as compiler/runtime/VM/CLI/toolchain by `selfhost/src/*.mn` (Stage 1/2/3) |
| C | `crates/mn-cli/src/native/bridge.c` | Legacy LLVM/MLIR AOT CPU bridge | Bypassed completely by pure native `.mn` syscall runtime |
| C | `crates/mn-backend-openvino/bridge.c` (515 LOC) | Optional OpenVINO SDK FFI | Remains optional integration only |
| C | `bootstrap/runtime/mn_runtime.c` (78 LOC), `mn_runtime.h` (29 LOC), `test_runtime.c` (30 LOC) | Standalone S02 bootstrap C shim (not linked into Stage 1) | Superseded by pure x86-64/AArch64 direct syscall runtime in `selfhost/src/runtime_native.mn` |
| Python | `scripts/*.py` (`verify.py`, `mn_package.py`, `c18_security.py`, `c20_release_gate.py`, `release/verify_docs.py`, etc.) | Repo verification, packaging, release gates | Core packaging/build/test/fmt/doc/prof/lsp functions implemented natively inside self-hosted `mn` binary |

## 3. Existing `bootstrap/mn/` Reality Audit

Files audited (10 `.mn` files, ~5,075 LOC):
- `lexer.mn` (202 LOC): ASCII-only byte lexer; no Unicode XID, no NFC, no script-mixing check, no confusable skeleton, no Mongolian keywords.
- `parser.mn` (236 LOC): Numeric RPN expression parser only.
- `ast.mn` (740 LOC): MBP-1 subset (English `fn`/`let`/`let mut`/`if`/`else`/`while`/`return`/`print`, flat prefix `Vec<i64>` encoding). No `module`/`import`/`pub`, structs, enums, generics, `match`, `for`/`loop`/`break`/`continue`, `f64` precision (truncates floats at `.`), tensors, or `move`.
- `checker.mn` (291 LOC): Name-hash/arity walk only; no type checking/inference, no mutability check, no move check, no exhaustiveness, no tensor shapes.
- `mir.mn` (643 LOC): Flat stack bytecode + RPN/integer-only VM.
- `vm.mn` (102 LOC): RPN integer evaluator only.
- `c_emit.mn` (123 LOC) & `cgen.mn` (371 LOC): Emit **C source code** (`#include <stdio.h>`, `long v[128]`), requiring an external C compiler (`cc`/`clang`).
- `driver.mn` (65 LOC) & `stage1.mn` (2,302 LOC): Concatenated S02 demo driver that reads a single file, emits C source, and exits. Cannot compile itself.

## 4. Legacy Compiler Pipeline vs Target Self-Hosted Pipeline

Legacy Stage 0 pipeline:
```text
.mn source -> Rust frontend (unicode-* crates) -> Rust AST/checker/HIR/MIR -> MNBC v1..17 -> Rust VM / Interpreter
                                                                           \-> (optional mlir feature) LLVM 19.1.7 + bridge.c + rustc 1.100.0 + cc -> .native
```

Target Self-Hosted pipeline (`selfhost/src/`):
```text
.mn source -> selfhost lexer (UTF-8/NFC/XID/dual-script) -> parser + multi-module loader -> sema (types/shapes/move/match)
           -> HIR / SSA MIR -> optimizer -> (a) MNBC v1..18 encoder/verifier -> MNVM
                                         -> (b) x86-64 / AArch64 direct machine codegen + syscall runtime -> internal ELF64 linker -> static executable / .o
                                         -> (c) WASM32 binary emitter -> .wasm
```

## 5. System Interfaces (NOT Foreign-Language Dependencies)
- Linux x86-64 / AArch64 kernel syscall ABI (`mmap`, `openat`, `read`, `write`, `close`, `chmod`, `newfstatat`, `unlink`, `mkdir`, `clock_gettime`, `getrandom`, `exit_group`)
- CPU instruction sets (x86-64 System V AMD64 / SSE2, AArch64 AAPCS64)
- Executable & object formats (ELF64 `ET_EXEC`/`ET_REL`, WebAssembly MVP binary format)

## 6. Previous C01–C20 / S01–S02 Status Check
- `C01_ACCEPTANCE_DECISION.md` through `C20_ACCEPTANCE_DECISION.md` all exist in repo root (historical `0.4.0-dev.3` milestones).
- `S01_*.md` and `S02_EXECUTION_PLAN.md` exist; `bootstrap/mn/` contains partial S02 MBP-1 C-emission demos only.
- No prior `U00`–`U20` or `AUTONOMOUS_*.md` files existed before this session.

## 7. Migration Plan
1. Add MNBC 18 collection/fs/time/random primitives + O(1) COW VM optimization + scoped `mn bootstrap` command in Stage 0 (preserving 100% existing defaults and MNBC 1..17 compatibility).
2. Add U14 standard library `.mn` modules (`std/fs.mn`, `std/time.mn`, `std/random.mn`, `std/device.mn`, `std/serialization.mn`, `std/sync.mn`, `std/net.mn`, and expand `std/core.mn`, `std/math.mn`).
3. Implement complete self-hosted compiler, optimizer, MNBC codec/verifier, MNVM, pure syscall runtime, x86-64/AArch64/WASM32 backends, ELF64 object writer + static linker, and CLI/ecosystem tools under `selfhost/src/`.
4. Execute Stage 0 -> Stage 1 -> Stage 2 (`env -i`) -> Stage 3 (`env -i`) bootstrap and verify bit-for-bit `SHA256(stage2_mn) == SHA256(stage3_mn)`.
5. Run clean-room conformance, negative, cross-target, tooling, benchmark, security, and full Stage 0 regression suites.
