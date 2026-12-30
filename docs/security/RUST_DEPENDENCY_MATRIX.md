# Rust Dependency Elimination Matrix & Native Runtime Completeness (`H02` / `H03` — VXNQR-MN-034)

## 1. Classification Key

- **(a) Stage-0 Bootstrap Only:** Needed strictly to compile `selfhost` into `stage1_mn` when starting from source without a prebuilt `stage3_mn`.
- **(b) Migrated / Ready in `.mn` (`selfhost/src/`):** Implemented in Mongolia itself and compiled by `stage1_mn -> stage2_mn -> stage3_mn` with zero Rust/libc dependency.
- **(c) Native C/C++ Runtime:** Portable C11 support runtime (`bootstrap/runtime/mn_runtime.c`) and native ABI bridge.
- **(d) External LLVM / MLIR / CUDA / OpenVINO Toolchain:** Optional hardware or external compiler backends; never required for default core build.
- **(e) Temporary Rust Compatibility Layer:** Remains in Rust for IDE/tooling, training CLI, signing/cache, or advanced host-security extensions until migrated into `.mn`.

## 2. Workspace Crate & Module Elimination Matrix (`H02`)

| Component | Path | Category | Self-Hosted `.mn` Counterpart | Notes / Remaining Gap |
|---|---|---|---|---|
| Core Frontend (Lexer/Unicode/Parser) | `crates/mn-core/src/frontend/` | **(a)** / **(b)** | `selfhost/src/{lexer,unicode,parser}.mn` | Both exist; Rust adds Phase 4 bidi/zero-width/combining hardening (`D01`/`D02`) — mirror into `selfhost/src/lexer.mn` & `unicode.mn` before retiring Stage-0. |
| Semantic / Type / Shape Checker | `crates/mn-core/src/engine/checker.rs` | **(a)** / **(b)** | `selfhost/src/sema.mn` | `sema.mn` handles self-hosted compilation; Rust adds full contract/effect/autodiff/dynamic-rank parity. |
| IR / MIR / Optimizer / Bytecode | `crates/mn-core/src/engine/{hir,verifiers,machine/}.rs` | **(a)** / **(b)** | `selfhost/src/{mir_ssa,opt,bytecode,mnvm}.mn` | Stage 3 compiles & executes MNBC natively and via MNVM; Rust adds 5 mandatory verifiers (`D04`) & `MNSG` auth (`B05`). |
| Native Codegen & Linker | `crates/mn-core/src/engine/machine/jit.rs` | **(b)** | `selfhost/src/{codegen_x86_64,codegen_aarch64,codegen_wasm,elf_linker}.mn` | `stage3_mn` emits standalone zero-libc ELF64 x86-64 binaries directly under `env -i PATH=/nonexistent`. |
| CUDA / OpenVINO / MLIR Backends | `crates/mn-core/src/engine/machine/{cuda,mlir}/`, `crates/mn-backend-openvino` | **(d)** | — | Optional external toolchain features; CPU reference & WGSL emitters work without GPU/LLVM. |
| Host Capabilities & Auth | `crates/mn-core/src/engine/host.rs`, `crates/mn-core/src/auth.rs` | **(e)** | Partial (`runtime_native.mn` syscalls) | Scoped capability tokens, HMAC-SHA256 `MNSG`, and `ReplayGuard` live in Rust; not yet ported to `runtime_native.mn`. |
| Interval Contract Verifier | `crates/mn-verify` | **(e)** | — | Zero-dep Rust crate for static bounds-check elimination and `requires`/`ensures` proofs. |
| Polyglot FFI & Bindgen | `crates/mn-ffi` | **(e)** | — | Zero-dep Rust crate generating `.h`, `.wit`, `.wasm`, Python/Rust bindings. |
| Content-Addressed Cache & Ed25519 | `crates/mn-cache` | **(e)** | — | Zero-dep Rust crate providing SHA-256 HIR cache and RFC 8032 Ed25519 signing. |
| CLI & Bootstrap Driver | `crates/mn-cli` | **(a)** / **(e)** | `selfhost/src/{main,tools}.mn` | `stage3_mn` replaces `build`/`run`/`compile`/`exec` for `.mn` programs; `mn-cli` still owns `bootstrap`, `pkg`, `emit-mlir`, and universal tooling. |
| Training CLI | `crates/mn-train` | **(e)** | — | Training harness (Rust compatibility layer); relies on `mn-core` autodiff & `MNG3` contracts. |
| LSP & DAP Server | `crates/mn-lsp` | **(e)** | — | Editor tooling (language server & debugger); not on self-hosting critical path. |
| OMNI-PEB Rust Core (`omni_rust_core`) | `rust_core/` | **(c)** / **(e)** | — | Standalone C-ABI accelerator for `syncslot`, `delta_tile`, `ternary`, and `oslot` (`VXN-107`). |
| Bootstrap C11 Runtime | `bootstrap/runtime/mn_runtime.{h,c}` | **(c)** | `selfhost/src/runtime_native.mn` | Hardened C11 POSIX runtime (bounded I/O, `O_CLOEXEC`, `EINTR` loops, overflow-checked `realloc`, ASan/UBSan clean). |

## 3. Native Runtime Completeness Audit (`H03`)

| Runtime Subsystem | `selfhost/src/runtime_native.mn` (Zero-libc) | `bootstrap/runtime/mn_runtime.c` (C11) | Rust VM (`mn-core`) | Honest Status |
|---|---|---|---|---|
| Allocator / Arena | Bump arena + slab free-list in `arena.mn` / `runtime_native.mn` | Overflow-checked `malloc`/`calloc`/`realloc` | Safe Rust allocator + `MNG3` slab pool | `FIXED AND TESTED` |
| File I/O | Linux raw syscalls (`open`/`read`/`write`/`close`) | POSIX `O_CLOEXEC`, `fstat` regular check, max-size cap, partial loops | `std::fs` + scoped capability gate | `FIXED AND TESTED` |
| UTF-8 Strings | Length-prefixed byte buffers & UTF-8 helpers | C string helpers | Strict UTF-8 + NFC/confusable/bidi guards | `PARTIALLY FIXED` (mirror Phase 4 Unicode checks into `selfhost/src/unicode.mn`) |
| Tensor Ops | 2D `f64` matmul/transpose/sum/print | N/A (minimal bootstrap I/O) | Full FP32/FP64/BF16/FP16/ternary/NF4 + `ResidentTensorDyn` | `PARTIALLY FIXED` (dynamic-rank tensors only in Rust) |
| Error Handling | Explicit `Result`/`Option` tags & exit codes | Non-zero return codes, no `abort()` on user data | Structured `Error { span, code, detail }` + `catch_unwind` FFI | `FIXED AND TESTED` |
| Threading / Async | Single-threaded synchronous Linux syscalls | Single-threaded | OS `spawn` + channels + cooperative `CancelToken` | `PARTIALLY FIXED` (native `.mn` threading not yet implemented) |
| Capability System | Not enforced at syscall boundary | Not enforced | Thread-safe revocable expiring `CapabilityToken` (`VXN-073`) | `PARTIALLY FIXED` (Rust VM only; port to `runtime_native.mn`) |
| FFI / Dynamic Library Loading | Not yet implemented in zero-libc ELF64 | C ABI caller via `rust_core` | `mn-ffi` bindgen + `rust_core` `extern "C"` | `PARTIALLY FIXED` (no `dlopen` in static zero-libc `stage3_mn`) |
| Stdlib (`std::*`) | `collections`, `error`, `fs`, `io`, `math`, `random`, `string`, `tensor`, `time` | Minimal bootstrap | Full bilingual EN/MN stdlib | `VERIFIED` (core subset verified in `verify_independence.sh`) |

## 4. Path to Full Rust Independence
1. Port Phase 4 Unicode security checks (`E_BIDI`, `E_ZERO_WIDTH`, `E_UNICODE_LIMIT`) into `selfhost/src/unicode.mn` and `selfhost/src/lexer.mn`.
2. Port `MNSG` HMAC-SHA256 envelope check (`auth.rs`) and capability scoping (`host.rs`) into `selfhost/src/runtime_native.mn`.
3. Add `dlopen`/FFI ABI trampoline and POSIX/futex threading in `runtime_native.mn` (or link against hardened `mn_runtime.c`).
4. Retire Stage-0 Rust only after `selfhost` passes the full 20-domain qualification suite independently.
