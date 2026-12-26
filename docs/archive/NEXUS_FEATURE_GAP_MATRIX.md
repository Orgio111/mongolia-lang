# NEXUS Feature Gap Matrix (N00)

Classification: `IMPLEMENTED_AND_VERIFIED` · `IMPLEMENTED_PARTIAL` ·
`IMPLEMENTED_UNVERIFIED` · `NOT_IMPLEMENTED` · `EXPERIMENTAL` · `BLOCKED` ·
`DEFERRED_BY_DESIGN`. Authority: source + this audit's test run.

| # | Capability | Class | Evidence / gap | Phase unlock |
|---|---|---|---|---|
| 1 | Bilingual lexer/parser/checker | IMPLEMENTED_AND_VERIFIED | `frontend/`, `checker.rs`; tests pass | — |
| 2 | Static rank-2 f64 tensors + matmul | IMPLEMENTED_PARTIAL | Rank-2/static/f64 only (`values.rs:17-21`) | N02 |
| 3 | N-dim / dynamic / symbolic shapes | NOT_IMPLEMENTED | `shape.rs` is Rust-side stub; source rejects (`TENSOR_TYPE_SYSTEM.md`) | N02 |
| 4 | Broadcasting, views, strides, reshape, slice, gather/scatter, concat | NOT_IMPLEMENTED | Absent | N02–N03 |
| 5 | Typed numerics: u8/u16/i8…/f32/bf16/f16/f64 | NOT_IMPLEMENTED | Only `i64/f64/bool/string` (`values.rs:5-22`) | N01 |
| 6 | Mutable buffers, safe views, ownership | NOT_IMPLEMENTED | Immutable values; C05 move only for strings/tensors (`KNOWN_LIMITATIONS.md:20`) | N03 |
| 7 | `while`, general iteration, closures | NOT_IMPLEMENTED | Bounded `for` over i64 seqs only (`KNOWN_LIMITATIONS.md:17`) | N04 |
| 8 | Generic collections / tuples / ByteBuffer | NOT_IMPLEMENTED | i64 seqs/sets/maps only | N04 |
| 9 | std::math (exp/log/sqrt/sigmoid/tanh/softmax…) | IMPLEMENTED_PARTIAL | `std/math.mn` has only `square` trait | N04–N05 |
| 10 | std::random, std::io/fs/time/device | NOT_IMPLEMENTED | Deferred per `KNOWN_LIMITATIONS.md:17` | N04 |
| 11 | Neural primitives (embedding, RMSNorm, LayerNorm, SwiGLU, RoPE, GQA, GRU) | NOT_IMPLEMENTED | `std/nn.mn` = scalar dense + toy MLP only | N05 |
| 12 | AD: reusable graph, multi-input, broadcast/gather grads | IMPLEMENTED_PARTIAL | Unary pure fns only (`KNOWN_LIMITATIONS.md:19`) | N06 |
| 13 | Compile-once training runtime | NOT_IMPLEMENTED | Per-batch source-gen (`mn-train/model.rs:16`) | N07 |
| 14 | CPU SIMD kernels (AVX2/FMA/VNNI) | NOT_IMPLEMENTED | Env hazard: global `-Ctarget-cpu=native` present; no in-tree kernels | N08 |
| 15 | Persistent CUDA runtime (ctx/streams/pools) | NOT_IMPLEMENTED | One-op-per-context worker (`KNOWN_LIMITATIONS.md:29`) | N09 |
| 16 | BF16/FP16 mixed precision, Tensor Cores | NOT_IMPLEMENTED | f64 strict only | N10 |
| 17 | Hardware detection API + `mn ai hardware` | NOT_IMPLEMENTED | No `mn-runtime::hardware` | N08.1/N09.1 |
| 18 | Streaming dataset engine | NOT_IMPLEMENTED | CSV-trained toy; no shards/manifests/cursors | N11 |
| 19 | MNMF model format | NOT_IMPLEMENTED | `.mnt` checkpoints only; plaintext datasets | N12 |
| 20 | Raw-byte baseline model | NOT_IMPLEMENTED | No byte alphabet in std | N13 |
| 21 | NEXUS Reflex (GRU) / Global Core (GQA+RoPE) in `.mn` | NOT_IMPLEMENTED | Prereqs #11/#7 missing | N14–N15 |
| 22 | Counterfactual router / exact-byte memory / compiler features | NOT_IMPLEMENTED | Research; needs #21 | N17–N19 |
| 23 | INT8/INT4 quantization + AVX-VNNI | NOT_IMPLEMENTED | No quantized types/kernels | N22 |
| 24 | CUDA graphs, hybrid planner, autotune cache | NOT_IMPLEMENTED | No persistent runtime | N24 |
| 25 | `mn ai` CLI (train/generate/quantize/benchmark…) | NOT_IMPLEMENTED | `mn-cli` has no `ai` subcommand yet | N07+ |
| 26 | JIT | DEFERRED_BY_DESIGN | C14 decision (`CURRENT_STATUS.md:64`) | — |
| 27 | Type-level generics beyond bounded scalar | EXPERIMENTAL→DEFERRED | Bounded scope documented | — |

**Reading:** the compiler spine (frontend → checker → interpreter/VM/MNBC/MLIR
subset) is verified; the entire numerical/AI surface above the rank-2 f64
layer is missing. NEXUS work therefore *extends* the engine rather than
replacing it, preserving MNBC reader compatibility per `AGENTS.md`.
