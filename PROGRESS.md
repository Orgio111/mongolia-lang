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
- [VERIFIED] Unified `TrainingGraph` (autodiff, operator fusion, activation checkpointing, liveness memory planner)
- [VERIFIED] Full pre-norm Transformer (RMSNorm, scaled RoPE, GQA Flash causal attention, SwiGLU, weight tying, CE): loss `3.6434 -> 0.0002` (12 tokens, 60 steps), ckpt bytes `15104 -> 1024`
- [VERIFIED] LoRA / rsLoRA (freeze/save/load/tamper/merge parity) & QLoRA NF4 double-quant (`7.74x` compression, loss `1.0725 -> 0.9911`)
- [VERIFIED] BitNet 1.58-bit (4-trit & row-packed 5-trit/byte `1.60` bits/w, QAT STE, `tools/cuda/bitnet158.cu`, AVX2 bench: `65536B -> 7168B`, `9.14x` smaller vs BF16, `bf16=0.418ms` vs `avx2_ternary=0.213ms` in test / `0.426ms` vs `0.189ms` in CLI)
- [VERIFIED] Static & Paged KV Cache (GQA, page boundary crossing `PAGE_TOKENS=16`, FP32/BF16/INT8 exact prefill+decode parity)
- [VERIFIED] PTQ/QAT quantization (`SQNR=50.53dB`) & Knowledge Distillation (teacher KL: CE-only `0.8375` vs KD `0.2274`)
- [VERIFIED] Atomic SHA-256 checkpointing (bit-exact resume parity + tamper check) & 4-rank TCP loopback Ring-AllReduce DDP (`mean=[2.5, 5.0, 7.5, 10.0]`)
- [VERIFIED] `std/ai/{lora,bitnet,kv_cache}.mn` registered & executed, `mn ai {train-demo,bitnet-bench,ddp-verify}` wired, `mn-ai` 7/7 release tests + `clippy -D warnings` clean

### Phase 5 — Universal Ecosystem (`crates/mn-pkg`, `std`, `mn-lsp`, `mn-dap`, FFI, SDK, Security)
- [VERIFIED] `crates/mn-pkg` (`mn pkg init/add/remove/update/build [--workspace]/publish --local/verify`, SemVer, local git & path deps, deterministic `mn.lock`, Ed25519 verify; `pkg_suite` 2/2 passed)
- [VERIFIED] Pure-Rust `mn_core::crypto` (FIPS 180-4 SHA-256/512, RFC 2104 HMAC-SHA256, RFC 8032 Ed25519 test vectors) + `std/{crypto,collections_ring,utf8,path,thread,channel,test}.mn` (EN/MN aliases, AST interpreter & MNBC 18 VM parity `2/2` passed)
- [VERIFIED] `mn-lsp` (tensor shape hover, `documentSymbol`, bilingual EN/MN completion) + `mn-dap` stdio DAP debugger (`lsp_dap_suite` 4 unit + 2 stdio passed) + DWARF `.debug_line` (`mn build --release -g` + `readelf`)
- [VERIFIED] Bidirectional C ABI/FFI (`#[repr(C)]`, `mn_slice_u8_t`/`mn_slice_i64_t`, `mn-ffi::interop` 5/5 passed, `mn-ir::ffi_bidirectional` 1/1 passed: C calling `libmnmath.so` & `.mn` exe calling `libchost.so`)
- [VERIFIED] `mn lint`, `mn doc` (MD/HTML), `mn bench`, `mn profile`, `editors/vscode/`, `llms.txt`, `SKILL.md`, `SECURITY.md` (`phase5_ecosystem` 2/2 passed)
- [VERIFIED] `mn release keygen/sign/verify/sbom` (SPDX 2.3, CycloneDX 1.5, SLSA v1.0), `inventory.py --root-only && check_sbom.py` exit 0 (`32` production packages, `44` notices), `clippy -D warnings` 0 warnings, `cargo test --workspace --offline` 100% pass

### Phase 6 — Mongolia v1.0 Release Qualification & Final Mongolian Report
- [NEXT] Coordinated `v1.0.0` version bump + SBOM regeneration + v1.0.0 self-host fixed-point rebuild
- [NEXT] `docs/SPEC_v1.0.md`, `docs/COMPATIBILITY.md`, `tests/conformance_v1/` (25+ bilingual tests)
- [NEXT] `.github/workflows/release.yml` + `scripts/release/build_v1_release.py` (double-build SHA-256 match + Ed25519 signature check)
- [NEXT] `scripts/qualify_v1.sh` -> `benchmarks/v1_qualification.json` + `benchmarks/V1_QUALIFICATION.md`
- [NEXT] Complete docs (`README.md`, `GETTING_STARTED.md`, `COMPILER_ARCHITECTURE.md`, `GPU_GUIDE.md`, `AI_ENGINE_GUIDE.md`, `ECOSYSTEM_GUIDE.md`, `RELEASE_NOTES_v1.0.md`) + `scripts/verify_doc_snippets.py`
- [NEXT] Final full verification sweep, `MORNING_REPORT.md` (100% Mongolian), final commit on `feat/mn-v1-overnight`
