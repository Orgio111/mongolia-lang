# NEXUS Implementation Plan (N00)

**Policy:** verified phases, smallest working model first (§33: "Prioritize a
small working model over a large incomplete framework"). Each phase ends with
its §30 acceptance gate: tests + differential checks + fmt/clippy + docs update.
Repo stays on branch `security-remediation-20261209`; **no push without explicit
authorization** (§30).

## Phase order & acceptance outputs

| Phase | Deliverable (executable, tested) | Gate evidence |
|---|---|---|
| N00 | 8 audit docs (this set); baseline test run recorded | `cargo test` output archived in `NEXUS_REPOSITORY_AUDIT.md §2` |
| N01 | `u8/i32/f32` scalar types + `bf16` storage type; checked conversions; EN/MN numeric tests | positive/negative tests both interpreters |
| N02 | General tensor value: rank + shape + strides + views; broadcast/reshape/transpose/slice/gather/scatter/concat/reductions; shape inference with runtime guards | §11 numerical contracts vs CPU reference; shape-limit diagnostics |
| N03 | Owned buffer handles, safe views, alias checks, memory accounting, bounded pools | aliasing negative tests; allocation-overflow tests |
| N04 | `while`, loop exprs, generic vectors, tuples, ByteBuffer; `std::math/random/io` in `.mn` | bilingual examples run via `mn` CLI |
| N05 | `std::nn`: embedding, linear, RMSNorm/LayerNorm, SiLU/SwiGLU, softmax, RoPE, GQA attention, GRU — reference implementations in `.mn` | per-op reference tests (§11) |
| N06 | Reverse+forward AD on parameter trees; broadcast/gather/GEMM/softmax/RMSNorm grads; VJP/JVP; stop-grad | finite-difference validation |
| N07 | Compile-once training graph: persistent param/optimizer buffers, runtime batches, direct tensor outputs; replaces `mn-train/model.rs` source-gen for new path | overfit-a-tiny-corpus smoke (stage A) |
| N08 | `mn-runtime::hardware` CPUID/OSXSAVE detection; scalar ref + AVX2/FMA kernels behind audited dispatch; AVX-VNNI INT8 (verified operand semantics); P/E-core scheduler (benchmarked policy) | scalar↔SIMD parity tests; `mn ai hardware` JSON |
| N09 | Persistent CUDA ctx/streams/events/pools; cuBLASLt GEMM; sm_89 kernels (fused RMSNorm/SwiGLU/RoPE); memory-efficient attention ref+kernel | CPU↔GPU parity; `mn ai devices` |
| N10 | BF16-first mixed precision (FP32 master weights/optimizer), FP16+loss-scaling fallback, TF32 opt-in; attention checkpointing; VRAM admission ≤5 GiB | BF16↔FP32 loss-curve parity; peak-VRAM measure |
| N11 | Streaming shards, manifests+checksums, deterministic sampling, dedup, resumable cursors; corpus generators from compiler tests/docs | cursor-resume + dedup tests |
| N12 | MNMF read/write (magic, directory, quantization meta, checksums, overlap/range validation, fuzz targets) + `.mnt` compat | fuzz + truncation suite |
| N13 | Raw-byte baseline trained from scratch; bits/byte reported | eval report (measured, not theoretical) |
| N14 | NEXUS Reflex (1-layer GRU-192) + fixed patching 4/8/16, in `std/ai/*.mn` | causality suite (§14) |
| N15 | Global Core: 6-layer GQA transformer, RoPE/RMSNorm/SwiGLU, KV cache; NEXUS Smoke trains + generates | §14 parity (teacher-forced ≡ incremental) |
| N16 | Entropy patching; learned boundary head (causal features only) | patch-size distribution + loss delta vs fixed |
| N17 | Counterfactual router: gain = L_reuse − L_refresh; budget reg.; route-collapse detection | router ablation (§27-E) |
| N18 | Exact-byte memory (256B window, scatter-add copy dist, learned gate) | identifier/number-copy accuracy |
| N19 | Compiler features (prefix-only) as auxiliary inputs; compiler-verified codegen check | pass-rate on held-out `.mn` prompts |
| N20 | NEXUS Nano (~11M params, §15 config) from scratch on RTX 4050 ≤5 GiB VRAM | training report w/ measured throughput |
| N21 | Bilingual SFT + compiler-verified code tuning | eval suite, no synthetic-claim inflation |
| N22 | INT8/INT4 group-wise quantization; AVX-VNNI + GPU paths; calibration stats in MNMF | pre/post quality+size table (§20.6) |
| N23 | GPTQ/AWQ-style calibration, QAT, LoRA — each independently gated | ablation only, ship winners |
| N24 | KV-cache/fusion/CUDA-graphs (shape-bucketed)/hybrid placement/thermal pause | benchmark matrix (§27) |
| N25 | Elastic latents, persistent state, SSM hybrids, ternary — research branches only | hypothesis reports |
| N26 | OpenVINO/ONNX interop for inference export | conformance vs MNMF |
| N27 | Full correctness/causality/security/memory audit; fuzz; dependency audit; SBOM | signed-off report |
| N28 | RC artifacts, model card, repro package, EN+MN docs | §32 checklist |

## Non-goals (explicit)

- No Python-in-runtime; Python only for reference experiments/differential tests.
- No fake/hardware-claimed features; unrun hardware tests = `BLOCKED`.
- No global `target-cpu=native`, no unrestricted fast-math; strict mode default.
- No BPE tokenizer anywhere in the NEXUS path (separate baseline only, §27-A).

## Cadence

One phase per work unit: implement → test (positive + negative + differential)
→ fmt/clippy → docs/registry update → per-phase report. Commit locally per
phase; never push/merge/publish without explicit authorization (§30).
