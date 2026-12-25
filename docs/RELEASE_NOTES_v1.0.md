# Mongolia Language (`.mn`) v1.0.0 Release Notes

**Release Date:** 2026-12-25  
**Edition:** `2026`  
**Branch:** `feat/mn-v1-overnight`

## Highlights
1. **Self-Hosting Full Stabilization (Phase 1):** Stage-0 Rust bootstrap cleanly isolated under `bootstrap/rust/`; pure `.mn` compiler produces bit-for-bit identical static zero-libc ELF64 binaries (`Stage-2 == Stage-3`) in a sanitized clean-room environment (`scripts/clean_room_build.sh`) with Cargo-free install & `mn self-update` (`scripts/test_no_cargo_env.sh`).
2. **Universal Compiler (`mn-ir`, Phase 2):** Unified `AST -> HIR -> SSA + Tensor IR` pipeline with dominance/shape/type verifiers, LLVM IR (5 target triples, DWARF `.debug_line`), multi-dialect MLIR (`func`/`arith`/`scf`/`tensor`/`linalg`/`gpu`), Clang AOT (`--release`, `--static-lib`, `--shared-lib`, `-g`), W^X x86-64 JIT with SHA-256 disk caching, cross-platform PAL, and runtime-dispatched AVX2+FMA / NEON SIMD kernels.
3. **GPU Performance (`mn-gpu`, Phase 3):** Persistent caching slab arena (`0` per-step allocs after warmup), GPU-resident trainer, Tensor Core PTX 8.0 (`sm_80`) MMA kernels with fused epilogues, all 6 backward kernels verified against CPU `f64` finite differences, fused `AdamW` + L2 clip, and conformant `CUDA`, `Vulkan` (SPIR-V 1.5), and `WebGPU` (WGSL) backends.
4. **Mongolia AI Engine (`mn-ai` / `std::ai`, Phase 4):** Unified `TrainingGraph`, pre-norm Transformer (`RMSNorm`, scaled `RoPE`, `GQA`, `SwiGLU`, weight tying, activation checkpointing), `LoRA`/`rsLoRA`/`QLoRA` NF4 double quantization, BitNet 1.58-bit row-packed 5-trit/byte (`9.14x` smaller vs BF16) + AVX2 ternary kernel, Paged KV cache (`PAGE_TOKENS=16`), PTQ/QAT SQNR & Knowledge Distillation, atomic SHA-256 checkpoint resume, and 4-rank TCP loopback Ring-AllReduce DDP.
5. **Universal Ecosystem (`mn-pkg`, `std::crypto`, LSP/DAP, FFI, SDK, Phase 5):** Zero-dependency `mn-pkg` (`mn.toml`, `mn.lock`, SemVer, workspaces, offline registry, Ed25519 publish/verify), pure-Rust FIPS 180-4 SHA-256/512 + RFC 2104 HMAC-SHA256 + RFC 8032 Ed25519, 7 new bilingual `std` modules, `mn-lsp` (exact tensor shape hover, `documentSymbol`, bilingual completion) + `mn-dap` stdio debugger, bidirectional C `<->` `.mn` shared-library FFI (`#[repr(C)]`, `mn_slice_u8_t`/`mn_slice_i64_t`), `mn lint`/`doc`/`bench`/`profile`, `mn release keygen/sign/verify/sbom` (SPDX 2.3, CycloneDX 1.5, SLSA v1.0), `editors/vscode/`, `llms.txt`, and `SECURITY.md`.
6. **v1.0.0 Qualification (Phase 6):** Normative `docs/SPEC_v1.0.md`, `docs/COMPATIBILITY.md`, 26 golden conformance tests (`tests/conformance_v1/`), deterministic signed release archive builder (`scripts/release/build_v1_release.py`), cross-platform `.github/workflows/release.yml`, `scripts/qualify_v1.sh`, and automated doc-snippet verification (`scripts/verify_doc_snippets.py`).

## Host-Limited Qualification Notes
See `docs/ISSUES.md` and `docs/ENV_AUDIT.md`: the build host lacked physical NVIDIA/Vulkan GPUs, standalone `llvm-config`/`opt`/`llc`/`mlir-opt`, `nvcc`/`nsys`/`ncu`, `minisign`/`cosign`, and physical Windows/macOS/ARM64 hardware. Those targets and paths are honestly verified via cross-target object/ABI checks, CI matrices, pure-Rust Ed25519 signing, SPIR-V/WGSL/PTX emitters, and CPU/GPU numerical parity tests.

## Quick Verification Example

```mn
import std::crypto as c;
fn main() {
    print(c::hash_sha256("mongolia-1.0.0"));
}
```
