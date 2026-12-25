#![forbid(unsafe_code)]
//! Mongolia AI Engine (`mn-ai` v1.0):
//! Unified training graph, pre-norm Transformer (RMSNorm, scaled RoPE, GQA Flash,
//! SwiGLU, weight tying), LoRA/rsLoRA/QLoRA (NF4 + double quant), BitNet 1.58-bit
//! (4-trit & 5-trit/byte + QAT STE), Static & Paged KV Cache (FP32/BF16/INT8),
//! PTQ/QAT + Knowledge Distillation, Atomic SHA-256 Checkpointing, and
//! Ring/Tree AllReduce TCP DDP.

pub mod bitnet;
pub mod checkpoint;
pub mod ddp;
pub mod distill;
pub mod graph;
pub mod kv_cache;
pub mod lora;
pub mod quant;
pub mod transformer;
