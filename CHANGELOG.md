## 0.4.0-dev.3 · `feat/mn-audit-fixes-v1` (Phases 0–7 autonomous audit-fix & v1.0 baseline)

- **Phase 0 (`a406968`):** Synced `release/SBOM.spdx.json` (`scripts/release/update_sbom.py`, `check_sbom.py` `EXIT=0`), fixed `mn repl` persistent multi-line bilingual `defs`/`lets` (zero spurious `E_MAIN`), protected `*.mnmf`/`data/*.mn` in `.gitattributes`, regenerated valid `data/rel_smoke.{mnmf,mn}` and added `E_BINARY_MODEL` guard, archived 256 historical root `.md` logs to `docs/archive/`, fixed inaccurate docs, guarded optional Python deps in `tests/`.
- **Phase 1 (`594b086`):** Replaced fake `if true` `Stmt::Spawn` with real OS-thread `End::Spawn`/`Op::Spawn` (`MNBC 19`, preserving `MNBC 1..=18`) and blocking `Mutex`+`Condvar` channels; replaced no-op `kernel.rs` placeholder with real WGSL & CPU SIMD lowering; added fast VM (`execute_fast`); added N-D `ShapeIR` (`shape.rs`) and multi-parameter reverse-mode AD `Tape` (`autodiff/tape.rs`).
- **Phase 2 (`48dc169`):** Closed `selfhost/src/` Universal syntax gap (`12/12` `stage3_mn check` PASS on `examples/universal/*.mn` and `examples/phase14/energy{,_mn}.mn`) with 3-way bit-for-bit fixed point (`stage1 == stage2 == stage3`); added safe-Rust cross-OS PAL (`crates/mn-core/src/pal.rs`).
- **Phase 3 (`534fa0f`):** Extended `crates/mn-core/src/simd.rs` (AVX2+FMA/NEON/scalar GEMM, RMSNorm, extreme-logit-safe Softmax, BitNet ternary, grouped NF4); added deterministic textual LLVM IR emitter & structural MLIR/LLVM verifiers (`mlir/llvm_ir.rs`); added safe-Rust unboxed Register-IR JIT (`machine/jit.rs`, `--jit`).
- **Phase 4 (`f891123`):** Added `GpuBackend` capability contract (`docs/GPU_CAPABILITY_CONTRACT.md`, `engine/gpu_contract.rs`), `Mng3SlabPool` zero-churn persistent slab pool, 8-kernel WGSL/CUDA emitters (`engine/gpu_emitters.rs`), 9-kernel `tools/webgpu/mn-webgpu-worker`, and clean SDK-less `OpenVinoError::SdkNotConfigured` diagnostic.
- **Phase 5 (`152f2fd`):** Exposed `mn-train` library API, wired unified `mn ai` (`train`, `eval`, `infer`, `quantize`, `distill`, `bench`), added Pre-norm Transformer (`RMSNorm`/`RoPE`/`GQA`/`SwiGLU`), `KvCache` (`Contiguous`/`SlidingWindow`/`Paged`, `FP32`/`BF16`/`INT8`), LoRA/rsLoRA + double-quant 4-bit NF4 QLoRA, BitNet 1.58b, Forward KL + Schulman `k3` Reverse KL distillation, atomic CRC-32 `MNMF` resume, and multi-threaded Ring-AllReduce DDP.
- **Phase 6 (`1061b36`):** Implemented pure safe-Rust FIPS 180-4 SHA-512 + RFC 8032 Ed25519 (`crates/mn-cache/src/ed25519.rs`), multi-file `mn-lsp` (workspace index, verbatim tensor-shape hover, bilingual EN+MN completion), JSON-RPC 2.0 `dap.rs` (`mn debug --dap` / `mn-debug --dap`), unified `mn pkg`/`lint`/`doc`/`lsp`/`debug`/`bench`/`sbom`, and VS Code extension (`editors/vscode/`).
- **Phase 7:** Reproducible build check, full verification sweep, `docs/SPEC_v1.0.md`, `docs/ISSUES.md`, `docs/audit/04_POST_FIX_GAP_SCORECARD.md`, and `MORNING_REPORT.md`.

## Phase 25 qualification

Phase 25 adds a qualification runner and a production SPDX consistency check. v1.0 remains on hold.

## Phase 24 development

Added the experimental MNLM 1 fixture and offline CPU generation API on the development branch. Compiler and bytecode formats retain their prior versions.

# Development update

## 0.4.0-dev.3 · C16 bounded offline package qualification

Hardened the offline package driver with deterministic source traversal, root/source/tests symlink rejection, required `src/main.mn` validation, lock integrity checks, and bounded compiler subprocesses. Added compiler-backed package regression to `scripts/verify.py`, 11 resolver/integration tests, fresh local-registry evidence, and C16 package qualification documents. Network registries, archives, publishing, signatures, yanking, sandboxing, and hosted provenance remain unimplemented; release gate remains HOLD. See `C16_BUILD_VERIFICATION.md` and `C16_ACCEPTANCE_DECISION.md`.

## 0.4.0-dev.3 · C15 bounded cross-platform qualification

Added C15 target support matrix, machine-readable platform evidence, and phase acceptance/build reports. Linux x86-64 GNU now has two-build archive reproducibility plus checksum, installer, bilingual example, negative diagnostic, and CLI exit-status evidence. Installed AArch64 Linux GNU, WASI, and Apple targets have locked compile-only checks. Foreign runtime/archive, hosted CI, signing, and provenance remain explicitly unqualified; release gate remains HOLD.

## 0.4.0-dev.3 · C14 bounded hybrid execution qualification

Added `JIT_ARCHITECTURE.md` and a bounded hybrid conformance harness. Interpreter, optimized/unoptimized MNVM, MNBC, and the supported Linux x86-64 native AOT subset passed recorded bilingual, control-flow, recursion, tensor, runtime-error, and shape-rejection fixtures. No executable JIT, Cranelift backend, tiering, OSR, deoptimization, or runtime code cache is claimed. See `C14_BUILD_VERIFICATION.md` and `C14_ACCEPTANCE_DECISION.md`.

## 0.4.0-dev.3 · C13 bounded GPU/device qualification

Re-executed the existing strict-f64 CUDA worker on an NVIDIA RTX 4050 with CUDA 13.5.79/NVRTC `compute_89`. English/Mongolian parity, rectangular matmul, elementwise arithmetic, sum, malformed protocol rejection, bounded failure diagnostics, cleanup, and `compute-sanitizer` passed. Fixed `tools/cuda/check_host.sh` executable mode. Current WebGPU rerun is blocked because Python `wgpu` is not installed. General GPU, NPU, hosted CI, cross-platform runtime, signing, and provenance remain outside qualification. See `C13_BUILD_VERIFICATION.md` and `C13_ACCEPTANCE_DECISION.md`.

## 0.4.0-dev.3 · C12 automatic differentiation qualification

Accepted bounded first-order pure scalar and static rank-2 `f64` AD evidence. Added six Rust regression tests for `grad`, `jvp`, `vjp`, bilingual aliases, graph-edge behavior, controlled rejection, and reference/MNVM/MNBC parity. Independent analytical and centered finite-difference checks passed. Fixed benchmark Cargo artifact discovery for hashed release `.rlib` output. Higher-order, control-flow/effect, multi-parameter, dynamic tensor, hosted, cross-platform, signing, and provenance gates remain outside scope. See `C12_BUILD_VERIFICATION.md` and `C12_ACCEPTANCE_DECISION.md`.

## 0.4.0-dev.3 · C11 tensor qualification

Accepted bounded static rank-2 CPU `f64` tensor evidence. Added bilingual elementwise, rectangular matmul, transpose/sum, static diagnostic, checked-limit, dynamic/N-D rejection, C05 move, and reference/MNVM/MNBC parity tests. Dynamic/N-dimensional tensors, views, strides, broadcasting, and device ownership remain outside the current specification. See `C11_BUILD_VERIFICATION.md` and `C11_ACCEPTANCE_DECISION.md`.

## 0.4.0-dev.3 · C10 CPU qualification

Accepted bounded Linux x86-64 CPU optimization evidence for strict O0-O3 native builds, runtime AVX2 dispatch with baseline fallback, sanitizer kernel checks, MLIR/native differential tests, and two current 4x4 benchmark gates. General SIMD, other targets, hosted CI, and release provenance remain outside this qualification.

## 0.4.0-dev.3 · Phase 18

Native O0–O3 builds use LLVM optimization pipelines and verified strict matmul. The four-column kernel selects AVX2 on capable CPUs. Explicit contract-matmul enables fused accumulation for that artifact. Added numerical, dispatch, PGO, link and performance tests. No source grammar or bytecode format change.

## 0.4.0-dev.2 · Phase 17

Added CPU AOT build and profile selection on Linux x86-64 GNU, strict row-major matmul, source line tables, recoverable arithmetic traps and atomic executable creation. The bytecode format and default compiler commands retain their Phase 16 behavior.

## 0.4.0-dev.1 · Phase 16

Added optional verified MIR-to-MLIR emission for bounded CPU scalar, match and static matrix programs. The command uses mlir-opt 19.1.7. The existing source execution and bytecode formats retain their behavior.

## 0.3.0-dev.2 · Phase 15

Adds a binary64 CPU neural-network module and optional mn-train runner. The runner supports deterministic mini-batches, SGD, Adam and AdamW, bounded CSV input, forward-only evaluation and versioned checkpoints with optimizer state. Existing source syntax and the MNBC wire format are preserved.

## 0.3.0-dev.1 · Phase 14

Adds bilingual first-order AD, typed scalar and matrix derivative rules, bounded expansion and checked MNBC 3 tensor helpers. Prior image formats remain readable.

## 0.2.0-dev.3 · Phase 13

Adds local module graphs and re-exports, bounded generic functions and data, static unary traits, exhaustive binary-enum handlers, integer collections and propagation, sequence iteration, tensor transpose/reduction, Unicode string inspection, project build/test commands and effect summaries. MNBC 2 carries extension instructions. The writer retains MNBC 1 for the legacy subset. See PHASE_13_REPORT.md and V0.2.0_RELEASE_READINESS.md.

# Changelog

## 0.2.0-dev.2 · recovered Phase 12

Adds verified typed MIR, MNBC 1, portable VM execution and opt-in backend selection. See PHASE_12_REPORT.md for the reconstruction and fresh local gates.

## 0.2.0-dev.1 · Phase 11

Resolves functions and immutable locals to deterministic IDs, verifies typed HIR before execution and exposes a canonical dump on CheckedProgram. Both keyword sets support explicit numeric conversions. Adds an experimental axis-equality API for future tensor shape guards. See LANGUAGE_SPECIFICATION_UPDATE.md.

## 0.1.2 · prepared release candidate

Added reproducible platform ZIPs, verified local-file installers, checksums, production Cargo SBOM, dependency license notices, support templates, distribution CI and paired benchmark regression detection. Compiler and runtime semantics remain at specification 0.1 revision 1. [Release notes](RELEASE_NOTES.md).

## 0.1.1 · foundation stabilization

- Identifiers combining extended Latin and Cyrillic now receive E_SCRIPT after NFC normalization. Files mixing English and Mongolian keywords continue to work. A previously accepted mixed-script identifier can require renaming.
- Decimal leading zeroes now preserve the signed i64 minimum. Public AST validation enforces finite literal payloads. A return type error points to its operand.
- CLI diagnostics clip long lines and render Unicode line and paragraph separators visibly. The draft Mongolian catalog covers additional allocation, limit and confusable errors. Error codes and CLI exit categories remain stable.
- Tensor allocation checks run at the final reservation boundary. Frames and argument lists use fallible reservations. Matrix multiplication accesses contiguous rows while preserving each cell’s contraction order.
- A failed init attempts rollback of files it created in a trusted directory. Added regression tests, a runtime fuzz target, advisory checks and a reproducible-build job. [Verification](PHASE_9_REPORT.md).

## Phase 8 audit · 2026-11-18

The [Phase 8 report](PHASE_8_REPORT.md) records the corrected v0.1.0 Linux candidate, its release/debug verification, security findings, benchmark and remaining gates. The [v3.0 compatibility matrix](EXPANSION_V3_MATRIX.md) now covers all 50 official areas and 620 listed items.

## 0.1.0 foundation candidate

Initial bilingual frontend, static checker, rank-2 f64 tensor interpreter, CLI, conformance tests,
versioned specification and future architecture proposals. See BUILD_REPORT for verification.
Not a stable ABI or production GPU/AI release.

## Phase 20 development checkpoint

Experimental CUDA worker adds MN_CUDA_DEVICE, MN_CUDA_BUDGET_BYTES, explicit launch stream, completion event and context ownership. See PHASE_20_REPORT.md.

## Phase 21 development

Experimental native WebGPU transpose preserves f64 storage bits. See WEBGPU_BACKEND_SPEC.md.

## Phase 22 development

Added standalone mn-lsp and instruction-level mn-debug. See EDITOR_EXTENSION_GUIDE.md.
