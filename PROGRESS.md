# PROGRESS — `mongolia-lang` (`.mn`) v1.0 Overnight Directive

**Branch:** `feat/mn-v1-overnight`  
**Base commit:** `ddcfc08`

## Phase Map & Live Status

### Step 0 — Initial Repository & Environment Audit
- [VERIFIED] Branch `feat/mn-v1-overnight` created (`f365c45`)
- [VERIFIED] `docs/ENV_AUDIT.md` & `docs/ISSUES.md` written
- [VERIFIED] Baseline `cargo test --workspace --locked` passed

### Phase 1 — Self-Hosting Full Stabilization
- [VERIFIED] Stage-0 Rust bootstrap isolated (`bootstrap/rust/README.md`, `bootstrap/rust/stage0.toml`, `scripts/build_stage0.sh`, `bootstrap/mn/README.md`)
- [VERIFIED] Self-hosted determinism audited & `self-update` implemented (`selfhost/src/main.mn`, `crates/mn-cli/src/main.rs`)
- [VERIFIED] 3-stage fixed-point bootstrap: `stage1 == stage2 == stage3 == 2e56498a0ab1290b6d1595a541acb981f453428cb6966388be2426f769c4493b` (1,347,576 bytes, static zero-libc ELF64)
- [VERIFIED] Clean-room reproducibility (`scripts/clean_room_build.sh`): Build A == Build B bit-for-bit identical
- [VERIFIED] Cargo-free install & self-update test (`scripts/install.sh`, `scripts/test_no_cargo_env.sh`): passed with `cargo`/`rustc` stripped from `PATH`
- [VERIFIED] `selfhost/verify_independence.sh`, `README.md`, `CHANGELOG.md`, `INSTALLATION_GUIDE.md` synced; `clippy` 0 warnings; workspace tests passed

### Phase 2 — Universal Compiler (`crates/mn-ir`)
- [VERIFIED] Created `crates/mn-ir`: canonical HIR round-trip, CFG/Phi SSA + Cooper-Harvey-Kennedy dominators, Tensor IR (static/sym shapes, layout, device, autodiff), type/dominance/shape/device verifier
- [VERIFIED] Wired `mn build --emit=hir|ssa|tir|llvm|mlir`, `mn build --release [--static-lib|--shared-lib] [-g]`, `mn run --jit` in `crates/mn-cli`
- [VERIFIED] LLVM IR (`.ll`, 5 triples, DWARF metadata) & multi-dialect MLIR (`func`/`arith`/`scf`/`tensor`/`linalg`/`gpu`) emitter + verifier
- [VERIFIED] CPU SIMD (`crates/mn-core/src/simd.rs`, `hardware.rs`): GEMM f32/f64, add/mul/SiLU/GeLU, RMSNorm, Softmax, BitNet 1.58 ternary AVX2/NEON; release 128x128 GEMM `0.342ms -> 0.255ms` (`1.34x`)
- [VERIFIED] W^X x86-64 JIT (`mmap`/`mprotect` + SHA-256 disk cache) == AOT == VM parity (`ir_pipeline` 4/4)
- [VERIFIED] Cross-platform PAL (`mn_ir::pal` + `dlopen` `.mn` `.so`), 5-target object qualification (`ELF64 x86_64/AArch64`, `COFF`, `Mach-O 64 x86_64/ARM64`), `.github/workflows/qualify.yml`; `clippy` 0 warnings

### Phase 3 — GPU Performance (`crates/mn-gpu`)
- [VERIFIED] Persistent `DeviceMemoryPool` (slab arena, stream-ordered, pinned staging, OOM guard; `0` allocs after Step 1)
- [VERIFIED] `GpuResidentTrainer` (20 steps, `h2d_count=20`, `d2h_count=5`, loss drops cleanly, `0.0307 ms/step`)
- [VERIFIED] Tensor Core `BF16`/`FP16`/`TF32` kernels (`tools/cuda/v1_tensor_core.cu`, `mn_gpu::ptx` PTX 8.0 + fused epilogues)
- [VERIFIED] All 6 backward kernels (`matmul`, `rmsnorm`, `rope`, `flash_causal_attn`, `swiglu`, `fused_ce`) pass CPU `f64` central finite-diff parity + fused `AdamW` wd mask + L2 clip + accum
- [VERIFIED] `docs/GPU_CAPABILITY_CONTRACT.md` + `CUDA`/`Vulkan` (SPIR-V 1.5 `0x07230203`)/`WebGPU` (WGSL) backends & conformance parity (`6/6` tests pass)
- [VERIFIED] Event profiler emitted `benchmarks/gpu/gpu_profile_metrics.json` & `GPU_BENCHMARK_REPORT.md` (128x128 GEMM `0.3132 -> 0.1920 ms`, `1.63x`, `21.85 GFLOPS/s`)

### Phase 4 — Mongolia AI Engine (`crates/mn-ai` + `std/ai/*.mn`)
- [NEXT] Unified training graph (autodiff, operator fusion, activation checkpointing, liveness memory planner)
- [NEXT] Full pre-norm Transformer (RMSNorm, scaled RoPE, GQA Flash causal attention, SwiGLU, weight tying, CE) + convergence test
- [NEXT] LoRA / rsLoRA (freeze/save/load/merge parity) & QLoRA (NF4 + double quantization + BF16 adapters)
- [NEXT] BitNet 1.58-bit (4-trit & 5-trit/byte packing, QAT STE, `tools/cuda/bitnet158.cu`, AVX2 kernel benchmark)
- [NEXT] Static & Paged KV Cache (GQA, batching, FP32/BF16/INT8, exact prefill+decode parity)
- [NEXT] PTQ/QAT quantization metrics & Knowledge Distillation (KL + CE gain test)
- [NEXT] Atomic SHA-256 checkpointing (exact resume parity), activation checkpointing, & 4-rank TCP DDP Ring/Tree AllReduce
- [NEXT] `std/ai/{lora,bitnet,kv_cache}.mn`, `mn ai` CLI wiring & Gate 4 commit

### Phase 5 — Universal Ecosystem (`crates/mn-pkg`, `std`, `mn-lsp`, `mn-dap`, FFI, SDK, Security)
- [NEXT] `crates/mn-pkg` (`mn pkg init/add/remove/update/build/publish --local/verify`, SemVer, workspaces, `mn.lock`)
- [NEXT] Pure-Rust `mn_core::crypto` (SHA-256/512, HMAC-SHA256, RFC 8032 Ed25519) + complete `std` modules (EN/MN aliases)
- [NEXT] `mn-lsp` enhancements & `mn-dap` DAP stdio debugger + DWARF `.debug_line` check + stdio integration tests
- [NEXT] Bidirectional C ABI/FFI (`#[repr(C)]`, slices, C->`.mn` and `.mn`->C shared libs)
- [NEXT] `mn lint`, `mn doc` (MD/HTML), `mn bench`, `mn profile`, `editors/vscode/`, `llms.txt`, `SKILL.md`
- [NEXT] `mn release keygen/sign/verify/sbom` (SPDX 2.3, CycloneDX 1.5, SLSA v1.0), `SECURITY.md` & Gate 5 commit

### Phase 6 — Mongolia v1.0 Release Qualification & Final Mongolian Report
- [NEXT] Coordinated `v1.0.0` version bump + SBOM regeneration + v1.0.0 self-host fixed-point rebuild
- [NEXT] `docs/SPEC_v1.0.md`, `docs/COMPATIBILITY.md`, `tests/conformance_v1/` (25+ bilingual tests)
- [NEXT] `.github/workflows/release.yml` + `scripts/release/build_v1_release.py` (double-build SHA-256 match + Ed25519 signature check)
- [NEXT] `scripts/qualify_v1.sh` -> `benchmarks/v1_qualification.json` + `benchmarks/V1_QUALIFICATION.md`
- [NEXT] Complete docs (`README.md`, `GETTING_STARTED.md`, `COMPILER_ARCHITECTURE.md`, `GPU_GUIDE.md`, `AI_ENGINE_GUIDE.md`, `ECOSYSTEM_GUIDE.md`, `RELEASE_NOTES_v1.0.md`) + `scripts/verify_doc_snippets.py`
- [NEXT] Final full verification sweep, `MORNING_REPORT.md` (100% Mongolian), final commit on `feat/mn-v1-overnight`
