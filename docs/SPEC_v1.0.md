# Mongolia Programming Language Specification (`v1.0` Qualification Baseline)

**Compiler Version:** `0.4.0-dev.3` (audited & hardened on branch `feat/mn-audit-fixes-v1`)
**License:** Apache-2.0 OR MIT

## 1. Core Language & Bilingual Parity
- Single canonical token, AST, HIR SHA-256 content hash, type-checker, and bytecode path for both English and Mongolian Cyrillic keywords.
- UTF-8 source with NFC-normalized identifiers; mixed-script identifiers (`E_SCRIPT`) and cross-script confusable skeletons (`E_CONFUSABLE`) are statically rejected.
- Universal syntax supported in BOTH `mn-core` and the self-hosted compiler (`target/selfhost/stage3_mn`):
  - SOV pipe operator `|>`
  - Hex/binary literals (`0x...`, `0b...`) and digit separators (`_`)
  - Binary `BitSlice` / `match_bits` pattern matching
  - Compile-time evaluation (`comptime let`, `comptime fn`, `comptime { ... }`)
  - Formal contract clauses (`requires`/`шаардана`, `ensures`/`батална`) verified by `mn-verify`
  - Memory placement annotations (`@stack`, `@arena`, `@heap`, `@gpu`, `@ram`) and `Allocator`
  - Quantized scalar types (`f8_e4m3`, `i4`, `trit`, `f16`, `bf16`) and `SIMD[f64, N]`

## 2. Execution Backends & Bytecode (`MNBC 1..=19`)
- Backward-compatible bytecode reader for `MNBC 1..=18`; `MNBC 19` adds `Op::Spawn` / `End::Spawn` for real OS-thread structured concurrency synchronized via blocking `Mutex`+`Condvar` channels.
- Execution engines:
  1. Safe-Rust AST reference interpreter (`mn run FILE`)
  2. Fast Rust bytecode VM (`mn run FILE --backend vm`)
  3. Safe-Rust unboxed Register-IR JIT (`mn run FILE --jit` / `--backend jit`)
  4. Independent self-hosted compiler (`selfhost/`, static zero-libc ELF64 Linux x86-64, AArch64 object, WASM32 emitter, 3-way bit-for-bit fixed point `stage1 == stage2 == stage3`)
  5. Optional MLIR/LLVM IR lowering (`--features mlir`, deterministic textual `.mlir` and `.ll` emitters with structural verifiers and optional external `mlir-opt-19` hook)

## 3. CPU SIMD & GPU Capability Contract
- `crates/mn-core/src/simd.rs` is the sole `#[allow(unsafe_code)]` module in `mn-core` (plus `rust_core/`). All other workspace crates (`mn-cli`, `mn-train`, `mn-lsp`, `mn-verify`, `mn-ffi`, `mn-cache`) enforce `#![forbid(unsafe_code)]`.
- Runtime-dispatched SIMD kernels: AVX2+FMA (x86_64), NEON (aarch64), and portable scalar fallback for dot, GEMM (`f32`/`f64`), RMSNorm, extreme-logit-safe Softmax, BitNet 1.58b ternary matmul, and grouped 4-bit NF4 matmul.
- See `docs/GPU_CAPABILITY_CONTRACT.md` for strict capability negotiation, `Mng3SlabPool` zero-churn persistent allocator, and 8-kernel WGSL + CUDA C++ emitters.

## 4. Native AI Engine (`mn ai` / `mn-train`)
- Pre-norm causal Decoder-only Transformer (`RMSNorm`, `RoPE`, `GQA`/`MHA`, `SwiGLU`, stable cross-entropy, analytic backprop, AdamW).
- KV Cache: `Contiguous`, `SlidingWindow`, and `Paged` (`block_size = 16`) with `Fp32`, `Bf16`, and `Int8` precision options.
- Adapters: LoRA (`alpha / r`), rsLoRA (`alpha / sqrt(r)`) with exact `merge()`/`unmerge()`, and double-quantized 4-bit NF4 QLoRA (`block_size = 64`, `>= 3.5x` memory reduction vs FP16, frozen base weights).
- BitNet 1.58b (`BitLinear158`): 2-bit packed ternary storage (`>= 14x` vs FP32) + STE QAT + SIMD/WGSL/CUDA parity.
- Knowledge Distillation v2: temperature-scaled Forward KL and Schulman `k3` non-negative Reverse KL estimator.
- Atomic CRC-32 `MNMF` full-state checkpointing (temp-file write, `sync_all`, rename; weights + AdamW `m`/`v` + LR + step + RNG state).
- Local multi-worker Ring-AllReduce DDP over real OS threads and `mpsc` ring channels.

## 5. Unified Developer CLI & Supply-Chain Security
- Unified `mn` binary exposes: `run`, `build`, `compile`, `bootstrap`, `exec`, `verify`, `disasm`, `check`, `test`, `fmt`, `verify-contracts`, `bindgen`, `cache`, `kernel-ir`, `repl`, `hardware`, `ai`, `pkg`, `lint`, `doc`, `lsp`, `debug` (`--dap`), `bench`, and `sbom`.
- `mn-lsp` provides multi-file workspace indexing, cross-file go-to-definition, verbatim tensor-shape hover, and bilingual EN/MN completion.
- `mn-debug --dap` / `mn debug --dap` implements standards-compliant JSON-RPC 2.0 DAP backed by `Executable::execute_traced_locals`.
- `mn-cache` provides FIPS 180-4 SHA-256, canonical HIR content hashing, FIPS 180-4 SHA-512, and RFC 8032 Ed25519 keygen/sign/verify (zero external dependencies).
- `mn sbom` and `scripts/release/check_sbom.py` verify SPDX 2.3 and CycloneDX 1.5 inventories against `Cargo.lock`.
- VS Code extension packaging lives under `editors/vscode/`.

## 6. Explicit Host-Blocked Runtime Scope
Hardware-dependent execution paths (physical NVIDIA CUDA / `sm_89` kernels, Vulkan/WebGPU live GPU dispatch, OpenVINO SDK `OPENVINO_ROOT`, and external `mlir-opt-19` binary verification) are cleanly capability-gated and documented in `docs/ISSUES.md`.
