# AUTONOMOUS DEPENDENCY MATRIX (U00 Audit -> U19 Final State)

## 1. Self-Hosted Toolchain (`stage3_mn`) Runtime & Build Dependency Matrix

| Component | Path | Implementation Language | Rust / Cargo Required? | C Compiler / `libc` / `ld` Required? | Python Required? | External Interface Used |
|---|---|---|---|---|---|---|
| Unicode & NFC Engine | `selfhost/src/unicode.mn` (353 LOC) | 100% `.mn` | No | No | No | None |
| Dual-Script Lexer | `selfhost/src/lexer.mn` (455 LOC) | 100% `.mn` | No | No | No | None |
| Multi-Module Parser & AST | `selfhost/src/parser.mn` (1,110 LOC) | 100% `.mn` | No | No | No | Linux file syscalls |
| Semantic & Shape Checker | `selfhost/src/sema.mn` (1,048 LOC) | 100% `.mn` | No | No | No | None |
| HIR / SSA MIR Lowerer | `selfhost/src/mir_ssa.mn` (1,917 LOC) | 100% `.mn` | No | No | No | None |
| SSA Optimizer | `selfhost/src/opt.mn` (401 LOC) | 100% `.mn` | No | No | No | None |
| MNBC v1..18 Codec & Verifier | `selfhost/src/bytecode.mn` (655 LOC) | 100% `.mn` | No | No | No | None |
| MNVM Execution Engine | `selfhost/src/mnvm.mn` (1,380 LOC) | 100% `.mn` | No | No | No | Linux syscalls via runtime |
| Native Runtime | `selfhost/src/runtime_native.mn` (1,939 LOC) | 100% `.mn` (machine-code emitter) | No | No (`ldd`: static) | No | Linux x86-64 kernel syscalls + SSE2 |
| Native Codegens | `selfhost/src/codegen_x86_64.mn` (932 LOC), `codegen_aarch64.mn` (243 LOC), `codegen_wasm.mn` (182 LOC) | 100% `.mn` | No | No | No | x86-64 / AArch64 ISA, WASM32 binary spec |
| Object Writer & Static Linker | `selfhost/src/elf_linker.mn` (289 LOC) | 100% `.mn` | No | No | No | ELF64 `ET_EXEC` / `ET_REL` ABI |
| Build System & Ecosystem Tools | `selfhost/src/main.mn` (512 LOC), `tools.mn` (308 LOC), `arena.mn` (424 LOC) | 100% `.mn` | No | No | No | Linux filesystem/process syscalls |
| Standard Library | `std/*.mn` (12 files, 358 LOC + built-in `io`/`string`/`collections`/`process`) | 100% `.mn` + runtime intrinsics | No | No | No | Kernel syscalls for IO/fs/time/random |

Verified under `env -i PATH=/nonexistent`: `stage2_mn` builds `stage3_mn` (bit-identical `1,223,488`-byte ELF64 binary, SHA-256 `820e75f996af5d8e03ebab7c36ad5913815068bb917d62822e238f1d548d0f91`) and compiles, links, tests, formats, documents, packages, and executes `.mn` projects without invoking any external executable or shared library.

## 2. Legacy / Stage 0 Workspace Crates (`Cargo.toml`, `0.4.0-dev.3`) — Preserved for Compatibility

| Crate | Path | Role After Self-Hosting | External Rust Crates (`Cargo.lock`: 25 total) | Foreign / System Dependencies |
|---|---|---|---|---|
| `mn-core` | `crates/mn-core` | Stage 0 seed interpreter/VM (builds `stage1_mn` from source if no seed binary is present) + reference test suite | `unicode-ident`, `unicode-normalization`, `unicode-script`, `bytemuck` | Optional `mlir`/CUDA/WebGPU bridges |
| `mn-cli` | `crates/mn-cli` | Stage 0 seed CLI (`mn bootstrap`) | `mn-core` | Optional legacy LLVM 19 + `bridge.c` AOT |
| `mn-train` | `crates/mn-train` | Legacy Rust model trainer (`publish = false`) | `mn-core` | Optional CUDA worker subprocess |
| `mn-lsp` | `crates/mn-lsp` | Full JSON-RPC stdio LSP server (complemented by self-hosted `stage3_mn lsp --check`) | `mn-core`, `crossbeam-channel`, `serde_json`, `lsp-server` | None |
| `mn-backend-openvino` | `crates/mn-backend-openvino` | Optional OpenVINO C SDK integration | None | `bridge.c`, OpenVINO C SDK (optional) |

## 3. Foreign-Language Source Audit & Disposition

| Language | Repository Files | Previous Role | Current Disposition (U19) |
|---|---|---|---|
| Rust | `crates/**/*.rs` | Sole compiler, VM, CLI, stdlib host | Demoted to **Stage 0 bootstrap seed & differential reference harness**; completely absent from `stage2_mn`/`stage3_mn` build and runtime |
| C | `crates/mn-cli/src/native/bridge.c` | Mandatory C bridge for LLVM 19 AOT | **Not used** by self-hosted native compiler (`runtime_native.mn` talks directly to Linux kernel syscalls) |
| C | `bootstrap/runtime/mn_runtime.c`, `mn_runtime.h`, `test_runtime.c` | S02 prototype C shim | **Superseded** by pure `.mn` native runtime; preserved untouched as historical S02 artifact |
| C | `crates/mn-backend-openvino/bridge.c` | Optional OpenVINO FFI | **Optional external integration only** |
| Python | `scripts/*.py` (`verify.py`, `c18_security.py`, `release/verify_docs.py`, `mn_package.py`) | Legacy repo CI/release scripts | **Optional CI verification scripts only**; `stage3_mn` provides native `build`, `test`, `fmt`, `doc`, `prof`, `debug`, `lsp --check`, `package`, `clean` without Python |
| `.mn` (S02) | `bootstrap/mn/*.mn` (~5,075 LOC) | Partial MBP-1 C-source emitter | **Superseded** by `selfhost/src/*.mn` (12,148 LOC); kept intact so existing repository tests pass |

## 4. System Interfaces Used Directly by `stage3_mn` (Permitted per Section U19)

- **Linux x86-64 Kernel Syscall ABI**: `read` (0), `write` (1), `close` (3), `mmap` (9), `chmod` (90), `unlink` (87), `mkdir` (83), `clock_gettime` (228), `exit_group` (231), `openat` (257), `newfstatat` (262), `getrandom` (318).
- **CPU Instruction Sets**: x86-64 System V AMD64 + SSE2 scalar floating-point (`codegen_x86_64.mn`), AArch64 AAPCS64 (`codegen_aarch64.mn`).
- **Standard Binary Formats**: ELF64 `ET_EXEC` and `ET_REL` (`elf_linker.mn`), WebAssembly MVP binary format v1 (`codegen_wasm.mn`), MNBC v1..18 bytecode (`bytecode.mn`).
