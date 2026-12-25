# Mongolia v1.0.0 AI Engine Guide (`mn-ai` / `std::ai`)

## 1. Core Capabilities
- **Unified `TrainingGraph`:** operator fusion (`MatMul+Bias+SiLU`) and liveness-based memory planning.
- **Pre-Norm Transformer:** `RMSNorm`, scaled `RoPE`, `GQA`/`MHA` causal Flash-style attention, `SwiGLU` FFN, weight tying, stable Log-Sum-Exp cross-entropy, and activation checkpointing (`15104 -> 1024` saved bytes in test config).
- **LoRA / rsLoRA / QLoRA:** zero-overhead merge parity (`W_merged = W_0 + scale * B @ A`), adapter save/load with tamper detection, and 4-bit `NF4` double-quantized QLoRA (`7.74x` compression).
- **BitNet 1.58-bit (`{-1, 0, +1}`):** 4-trit and row-packed 5-trit/byte (`1.60` bits/weight, `9.14x` smaller vs BF16), QAT STE training, `tools/cuda/bitnet158.cu`, and AVX2 CPU ternary kernel.
- **Paged KV Cache:** `PAGE_TOKENS = 16`, GQA support, `FP32`/`BF16`/`INT8` cache precision, exact prefill + incremental decode parity across page boundaries.
- **Quantization & Distillation:** affine INT8 (`SQNR = 50.53 dB`) and Forward KL + CE knowledge distillation.
- **Checkpointing & DDP:** atomic SHA-256 checksummed checkpoints (bit-exact resume parity) and 4-rank TCP loopback Ring-AllReduce DDP.

## 2. Built-in CLI Commands

```bash
mn ai train-demo --steps 20
mn ai bitnet-bench
mn ai ddp-verify
```

## 3. Using `std::ai` Modules from `.mn`

```mn
import std::ai::lora as lora;
import std::ai::bitnet as bitnet;
import std::ai::kv_cache as kv;
fn main() {
    print(lora::rslora_scale(8.0, 4));
    print(bitnet::round_clip_trit(0.8, 0.5));
    print(kv::logical_page(20));
}
```
