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
- CUDA: one-process-per-op f64 worker only (sm_89 PTX). No persistent
  context, no BF16 CUDA training, no Tensor-Core GEMM path. CPU→GPU
  fallback is never silent: unsupported device work errors.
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
