# Environment & Repository Audit (`docs/ENV_AUDIT.md`)

**Date:** 2026-12-25 (UTC)  
**Branch:** `feat/mn-v1-overnight`  
**Base commit:** `ddcfc08` (`Merge pull request #8 from Orgio111/audit/fix-omni-peb-and-selfhost-v3`)  
**Workspace version (at Step 0):** `0.4.0-dev.3` (`Cargo.toml`)

## 1. Host Hardware & OS

| Item | Value |
|------|-------|
| OS / Kernel | `Linux devbox 6.18.65 #1-DevBox SMP PREEMPT_DYNAMIC x86_64 GNU/Linux` (Ubuntu 24.04) |
| Architecture | `x86_64` |
| CPU | `INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.10GHz` (4 logical cores) |
| Memory | 15 GiB RAM (14 GiB available), 8.0 GiB Swap |
| Verified CPU ISA flags | `sse2`, `sse4_1`, `sse4_2`, `avx`, `avx2`, `fma`, `f16c`, `bmi1`, `bmi2`, `avx_vnni`, `avx512f`, `avx512_bf16`, `avx512_vnni`, `avx512_fp16`, `sha_ni` |
| Physical GPU | None visible (no PCI VGA/NVIDIA device, no `/dev/nvidia*`, no `/dev/dri*`) |

## 2. Installed Toolchain Audit

| Tool | Status | Version / Path |
|------|--------|----------------|
| `rustc` | FOUND | `1.100.0` (`/opt/cargo/bin/rustc`) |
| `cargo` | FOUND | `1.100.0` (`/opt/cargo/bin/cargo`) |
| `clang` | FOUND | `Ubuntu clang 18.1.3` (`/usr/bin/clang`, registered targets include `x86-64`, `aarch64`, `arm64`, `nvptx64`, `wasm32`, `wasm64`) |
| `gcc` / `g++` | FOUND | `13.3.0` (`/usr/bin/gcc`, `/usr/bin/g++`) |
| `python3` | FOUND | `3.12.16` (`/opt/pyenv/shims/python3`) |
| `node` | FOUND | Node.js 22 (verified during prior audit; supports WebAssembly `BigInt` execution) |
| `cmake` / `ninja` | FOUND | `cmake 3.28.3`, `ninja 1.11.1` |
| `gpg` | FOUND | `GnuPG 2.4.4` (`/usr/bin/gpg`) |
| `ssh-keygen` | FOUND | `/usr/bin/ssh-keygen` |
| `sha256sum` | FOUND | GNU coreutils `9.4` (`/usr/bin/sha256sum`) |
| `readelf`, `ar`, `nm`, `strip` | FOUND | `/usr/bin/*` |
| `llvm-config`, `opt`, `llc`, `mlir-opt` | MISSING | Standalone LLVM/MLIR CLI tools not installed (`/usr/lib/llvm-18` contains clang tooling only) |
| `nvcc`, `nvidia-smi`, `nsys`, `ncu` | MISSING | No CUDA toolkit or NVIDIA driver on cloud VM |
| `vulkaninfo` | MISSING | No Vulkan loader/ICD tools |
| `wasm-tools` | MISSING | Pure-Rust `.wasm` binary emitter + `node` execution used instead |
| `qemu-aarch64` | MISSING | Cross-compilation ELF/Mach-O/COFF header verification via `clang --target=...` |
| `minisign`, `cosign` | MISSING | Built-in pure-Rust RFC 8032 Ed25519 signing/verification implemented in `mn-core::crypto` |

## 3. Existing Repository Structure

- **Rust workspace crates (`Cargo.toml`):**
  - `crates/mn-core`: bilingual lexer/parser (`frontend/`), HIR/MIR/bytecode VM (`engine/`), `simd.rs`, `hardware.rs`, `model_format.rs`, `diagnostics.rs`, `shape.rs`
  - `crates/mn-cli`: CLI driver (`mn`), optional `mlir` / native AOT features
  - `crates/mn-verify`: interval abstract interpretation contracts & bounds-check elimination (`#![forbid(unsafe_code)]`)
  - `crates/mn-ffi`: `extern "C"`, `.h`/`_abi.c`, `.wit`/`.mjs`/`.wasm`, Python `ctypes`, Rust bindings (`#![forbid(unsafe_code)]`)
  - `crates/mn-cache`: canonical HIR SHA-256 content-addressed build cache (`#![forbid(unsafe_code)]`)
  - `crates/mn-train`: CPU training CLI (Nano GRU, BitLM trigram, LoRA/NF4 head adapter, distillation, packing)
  - `crates/mn-lsp`: LSP server (`mn-lsp`) and line-stepping debugger (`mn-debug`)
  - `crates/mn-backend-openvino`: optional OpenVINO bridge
- **Self-hosted `.mn` compiler (`selfhost/src/`):**
  - `main.mn`, `arena.mn`, `unicode.mn`, `lexer.mn`, `parser.mn`, `sema.mn`, `mir_ssa.mn`, `opt.mn`, `bytecode.mn`, `mnvm.mn`, `codegen_x86_64.mn`, `codegen_aarch64.mn`, `codegen_wasm.mn`, `elf_linker.mn`, `runtime_native.mn`, `tools.mn`
  - `selfhost/verify_independence.sh`: checks Stage-2 == Stage-3 fixed point, zero-libc ELF64, 5-way parity, cross-targets, negative suite, benchmarks
- **Historical bootstrap demos (`bootstrap/`):**
  - `bootstrap/mn/`: S02 expression subset demos (`lexer.mn`, `parser.mn`, `checker.mn`, `vm.mn`, `c_emit.mn`)
  - `bootstrap/runtime/`: standalone `mn_runtime.c`
- **Standard library (`std/`):**
  - `core.mn` (MNBC v8 compatible), `math.mn` (MNBC v8 compatible), `nn.mn`, `tensor.mn`, `fs.mn`, `time.mn`, `random.mn`, `device.mn`, `serialization.mn`, `sync.mn`, `net.mn`
  - `std/ai/`: `adapter.mn`, `bitlinear.mn`, `bitlm.mn`, `byte.mn`, `compiler.mn`, `distill.mn`, `global.mn`, `memory.mn`, `nano.mn`, `patcher.mn`, `reflex.mn`, `router.mn`, `structured.mn`, `transformer.mn`
- **Scripts & tooling:**
  - `scripts/verify_reproducible.py`, `scripts/mn_package.py`, `scripts/release/*.py`, `scripts/release/sign.sh`
  - `tools/cuda/`, `tools/mlir/`, `tools/webgpu/`, `tools/openvino/`
  - `.github/workflows/`: `ci.yml`, `distribution.yml`, `candidate-provenance.yml`, `nexus-qualification.yml`, `rust.yml`

## 4. Compatibility Invariants Identified
- `std/core.mn` and `std/math.mn` must stay MNBC v8 compatible (no `>` or `while` or v9+ builtins inside them).
- `mn build --target cuda` must remain exit code `2` with `"Unsupported"` in stderr (`crates/mn-cli/tests/cli.rs`).
- `mn check FILE` (text mode) returns exit `0` with empty stdout on valid source.
- `mn init [DIR]` refuses to overwrite existing `mn.toml` or `main.mn` with exit `2`.
- Keep workspace version at `0.4.0-dev.3` during Phases 1–5; bump cleanly to `1.0.0` in Phase 6.
