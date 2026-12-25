# PROGRESS — `mongolia-lang` (`.mn`) v1.0 Overnight Directive

**Branch:** `feat/mn-v1-overnight`  
**Base commit:** `ddcfc08`

## Phase Map & Live Status

### Step 0 — Initial Repository & Environment Audit
- [DONE] Branch `feat/mn-v1-overnight` created
- [DONE] `docs/ENV_AUDIT.md` & `docs/ISSUES.md` written
- [NEXT] Baseline `cargo test --workspace --locked` verification & Step 0 commit

### Phase 1 — Self-Hosting Full Stabilization
- [NEXT] Isolate Stage-0 Rust bootstrap (`bootstrap/rust/`, `scripts/build_stage0.sh`, `bootstrap/mn/README.md`)
- [NEXT] Self-hosted determinism audit & `self-update` subcommand (`selfhost/src/main.mn`, `crates/mn-cli/src/main.rs`)
- [NEXT] 3-stage fixed-point bootstrap (`Stage-0 -> Stage-1 -> Stage-2 -> Stage-3`, `sha256(S2) == sha256(S3)`)
- [NEXT] Clean-room build reproducibility script (`scripts/clean_room_build.sh`) + `scripts/verify_reproducible.py`
- [NEXT] Cargo-free install & upgrade test (`scripts/install.sh`, `scripts/test_no_cargo_env.sh`)
- [NEXT] Sync `README.md`, `CHANGELOG.md`, `INSTALLATION_GUIDE.md` & Gate 1 commit

### Phase 2 — Universal Compiler (`crates/mn-ir`)
- [NEXT] Create `crates/mn-ir`: HIR (canonical round-trip), SSA (CFG/Phi/dominators), Tensor IR (shapes/layout/device/autodiff), verifier
- [NEXT] Wire `mn build --emit=hir|ssa|tir|llvm|mlir`
- [NEXT] LLVM IR emitter (`.ll`, 5 target triples, DWARF metadata) & MLIR dialect emitter (`func`/`arith`/`scf`/`tensor`/`linalg`/`gpu`)
- [NEXT] CPU SIMD expansion (`crates/mn-core/src/simd.rs`, `hardware.rs`): GEMM, elementwise, RMSNorm, Softmax, BitNet 1.58 ternary AVX2
- [NEXT] AOT (`mn build --release [--static-lib|--shared-lib]`) & in-memory W^X x86-64 JIT (`mn run --jit`)
- [NEXT] Cross-platform PAL (`mn_ir::pal`), `tests/runtime_qual/`, 5-target `clang` object qualification, `.github/workflows/qualify.yml` & Gate 2 commit

### Phase 3 — GPU Performance (`crates/mn-gpu`)
- [NEXT] Persistent `DeviceMemoryPool` (slab arena, stream-ordered, pinned staging, OOM guard, zero-realloc reuse)
- [NEXT] `GpuResidentTrainer` (persistent weights/activations/grads/AdamW states, minimal H2D/D2H)
- [NEXT] Tensor Core `BF16`/`FP16`/`TF32` kernels (`tools/cuda/v1_tensor_core.cu`, `mn_gpu::ptx`, fused epilogues)
- [NEXT] 6 GPU backward kernels + fused `AdamW` + global L2 norm clipping + gradient accumulation (`CPU f64` finite-diff parity)
- [NEXT] `docs/GPU_CAPABILITY_CONTRACT.md` + `CUDA`/`Vulkan` (SPIR-V 1.5)/`WebGPU` (WGSL) backends & conformance suite
- [NEXT] Real event-timer profiling & `benchmarks/gpu/` artifacts & Gate 3 commit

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
