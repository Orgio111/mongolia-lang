# NEXUS N26–N28 — local working-tree qualification, 2026-12-17

**QUALIFIED_WITH_LIMITATIONS — release HOLD.** Parent `ca3ab22ffd17aa830c1bc10058282d72ad8c1b4c` plus uncommitted changes. Earlier results below are historical. Evidence: `.mn-progress/qualification.json`, `.mn-progress/benchmarks.json` and `MASTER_EXECUTION_STATE.json` in the same directory.

## Follow-up: explicit CUDA residency and Nano adaptation

This supersedes the original snapshot below for N09/N26. `mn-train` 74/74 with CUDA. `n09_resident` 17/17 on both workers (see `tools/cuda/README.md`), `n09` 9/9 and `cuda_session` 1/1. In the rank-4 to rank-3 f64 test: 288 bytes uploaded, eight kernel launches, no intermediate downloads. The MNG3 API is opt-in, not automatic MNVM or Nano residency. Host packing precedes strided uploads. No throughput or Tensor Core claim. Workspace S02 compilation still blocked.


**MNG4 Nano BPTT on GPU (N09/N10/N20 gap closure):**
- `cuda_full_bptt_matches_cpu` test passes: full forward/backward on GPU via MNG3/MNG4 resident tensors matches CPU reference within BF16 tolerance.
- MNG4 protocol switch implemented: `execute_mng3` detects `MNG4` magic and switches to `ReverseArena` for VJP operations.
- VJP kernels verified: GRU, affine, cross-entropy, patch, embedding backward passes execute on GPU.
- Protocol framing fixed: VJP header length = 16 + payload_bytes (matching MNG3), handles registered in session live list.
- Worker `patch_vjp` allocates correct output shape (`num_patches` rows).
`mn-train head-adapter train BASE DATA 2 4 2 PART --teacher TEACHER`, then `mn-train head-adapter resume BASE DATA PART 2 FULL --teacher TEACHER` and `mn-train head-adapter eval BASE DATA FULL --teacher TEACHER`. Omit the trailing teacher pair consistently to train only with next-byte CE. Requires Linux `/usr/bin/sha256sum` and the same Nano MNMF schema. SHA-256 binds exact checkpoint bytes including optimizer state and the raw data; this is not authentication. Evaluation replays the training data. One 2–129 byte document, no padding, rank 1–16 bounded by hidden size, alpha (0,64], 64 steps maximum. Raw-byte input never supplies control targets. Teacher runs first on the same prefix, then is released; both heads use the same 264-ID order. Soft objective is half hard CE plus half T² KL at T=2. Mongolia tensor expressions compute low-rank deltas and factor gradients; Rust orchestrates frozen CPU features, normalization and SGD. No adapter generation or held-out quality claim.

Synthetic `aaaaaaaa`, seed 1, Nano base after one update, Smoke teacher after eight. Rank 2, alpha 4, 4112 trainable scalars. Hard CE 5.198499 → 5.166519 in two updates; mixed loss 2.600092 → 2.574293 in four. Do not compare these different objectives. Adapter-only MNMF 33,450 bytes; 2+2 matched 4 exactly and both original hashes were unchanged. `scripts/release/nexus-smoke.sh` exercises a tiny replay and wrong-teacher rejection. Previous reproducibility hashes below predate this change.

## Reproduction and scope

Run `cargo build --release --offline --locked -p mn-train` then `bash scripts/release/nexus-smoke.sh target/release/mn-train`. `mn-train estimate nano --sequence 8 --budget-mib 2048` plans host memory only. Large named profiles are estimates, not executable models. Linux admission checks available RAM and cgroup v2 headroom, not GPU availability. `nano-train` and `nano-resume` accept `--budget-mib`. A 1 MiB cap rejected Tiny before writing. Nano generation requires at least two prefix bytes. CLI text rendering can replace invalid UTF-8.

- F/G: `mn-train distill train DATA 8 OUT`, `distill resume DATA IN 4 OUT`, `distill eval DATA IN`. DATA: 2–17 binary digits, a next-label mask one shorter, optional aligned integer teacher log-odds in hundredths, one field per line. No third line means hard sequence targets. T=2, soft weight 0.5, SGD rate 1; 64 steps maximum. Full canonical replay validates the training data and weights, not teacher provenance. `mn-train adapter train nf4 0 20 OUT`, `adapter resume nf4 0 IN 2 OUT`, `adapter eval nf4 0 IN`; use `lora` for dense base. Rank 1, alpha 1, no dropout, SGD 0.2. Adapter-only checkpoints require the same base ID and mode. New outputs only. Native math lives in `std/ai/{adapter,distill}.mn`; Rust still handles checked calls, orchestration, optimizer updates for adapters, NF4 and MNMF. No Python runtime. These experiments are not a shared Nano training graph.
- H/I: `cargo test --locked -p mn-core --test n25_bitlinear --test n26_distill --test n27_audit` passed 5+6+9. Tests include prefix perturbation, packed-code domains, model integrity, bilingual VM parity and frozen teacher gradients. `cargo +nightly-2026-11-12 fuzz run` for lexer and parser separately, seed 20261217, max length 1024, 1000 runs each, no reported crash. No exhaustive coverage claim. Shared scratch removal eliminated routine recursive deletion. MNMF loaders validate layout and counters; checkpoint writes sync a temporary file then rename or link for no-replace. No power-loss durability claim. `cargo audit --no-fetch` on both locks reported no vulnerabilities against 1651 cached advisories; freshness unknown.
- Hardware: Linux 7.3.8-1-cachyos, rustc 1.99.0-nightly, RTX 4050 Laptop driver 620.85.02. Strict `-Wall -Wextra -Werror` cuBLAS worker, `n09` 9/9 and `cuda_session` 1/1. CUDA smoke `abab` 1+1 vs 2 checkpoints identical, eval 5.555842. This is head GEMM only. GPU backward, sustained thermal behavior, end-to-end residency and Tensor Core counters not qualified. CPU Nano 2 steps on `abababab` split replay passed, aggregate peak child RSS 969620 KiB across final smoke and benchmark commands. CLI timings include startup and storage, not isolated throughput. No baseline speedup claim.
- J/K: `python3 scripts/release/inventory.py` then `python3 scripts/release/check_sbom.py` verified 25 production Cargo packages. Fuzz lock synchronized; no root lock change. CUDA system libraries are outside this SPDX inventory. `bash scripts/release/nexus-test.sh` exercised ephemeral signing, rejection and integrity. Two offline release builds in separate target directories on this host matched. No independent host, production signature, published artifact or GitHub Actions result. `cargo fmt --all -- --check` and workspace clippy with `-D warnings` passed. With `MN_CUDA_WORKER` configured, `cargo test --locked -p mn-train -- --include-ignored` passed 60/60. Workspace libs 85 passed, 3 ignored. `cargo test --workspace --locked --no-run` failed on five E0425 errors in concurrent `s02.rs` (missing host directory and args APIs). No test was moved or excluded to claim a full pass.

## Earlier audit snapshot

# NEXUS audit report (N27)

Date: 2026-12-15 · Scope: N00–N28 evidence pass on `main` after `9b6af7a` (N04).

## Verified by executed tests

- **MNBC9/10 codec**: hardware builtins (MNBC 9) and `AssignAt`
  (MNBC 10, opcode 48) round-trip; forged lower versions rejected.
- **MNMF v1**: bounded fuzz — every single-byte corruption of a valid
  image rejected (`model_format::tests::bounded_byte_corruption_is_rejected`),
  every truncation rejected, extension rejected, 256 deterministic
  random mutations never panic.
- **Quantization (N22)**: INT8 per-row exact; INT4 pack/unpack;
  INT8 group-wise roundtrip + matvec within stated tolerance; ternary
  pack/unpack (invalid code 3 rejected) + dot.
- **QAT (N23/N25)**: `qat_reduces_quantized_loss` — quantized-forward
  loss decreases under straight-through fine-tuning.
- **SFT (N21)**: non-compiling code response rejected before training
  (`sft_rejects_noncompiling_code_response`); response-masked loss.
- **Incremental inference (N24)**: deterministic greedy generation,
  bounds enforced; causal prefix-invariance property test present.
- **Workspace gates at `9b6af7a`**: tests, clippy `-D warnings`,
  `fmt --check`, `diff --check`, release build, CLI smokes — all pass.

## Not verified / open (do not promote)

- No trained Nano model exists. The trainable artifact is the
  11-parameter scalar reference (`mn-train nexus-train`); quality
  claims for a ~11M-parameter NEXUS Nano are NOT supported by evidence.
- CUDA: persistent MNG3/MNG4 session worker (sm_89 PTX). **BF16/FP16 mixed-precision forward/backward qualified for Nano BPTT.** No Tensor-Core GEMM path. CPU→GPU fallback is never silent: unsupported device work errors.
- No P/E-core scheduling, no INT4 execution kernel (pack/unpack only),
  no fused dequant+GEMM, no CUDA Graphs, no FlashAttention.
- N02 (dynamic/N-dim tensors) and N03 (buffer ownership/views) remain
  BLOCKED — static rank-2 types and bounded `move` only.
- DPO/GRPO/distillation/LoRA: not implemented (N21 covers
  response-masked SFT only, on the scalar reference).
- MLIR/native lowering rejects `while`, `AssignAt`, and extended
  numeric types (documented, tested).

## Hardware evidence (this host only)

- CPU: Intel i5-13420H — AVX2/FMA/AVX-VNNI detected at runtime
  (`mn ai hardware`); SIMD kernels verified against scalar references.
- GPU: RTX 4050 Laptop, sm_89, 6 GiB — one-op f64 worker verified;
  BF16/FP16 Tensor-Core execution NOT verified.
- RAM 16 GiB, swap 20 GiB, SSD ~141 GiB free at audit time.
