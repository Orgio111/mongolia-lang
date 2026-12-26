# NEXUS Repository Audit (N00)

**Audited:** 2026-12-13 · **HEAD:** `c639fabe7067bd96e84c54a855d35aa5438d895b`
**Branch:** `security-remediation-20261209` (HEAD == `origin/main`)
**Workspace version:** `0.4.0-dev.3` · **Release gate:** `HOLD`

This document supersedes stale descriptions when evidence conflicts. Earlier
phase/V1 reports are historical snapshots unless re-verified here.

## 1. Repository shape (evidence)

| Item | Evidence |
|---|---|
| Root | `/home/arajim/Documents/mongolia-lang` |
| Rust workspace members | `mn-core`, `mn-cli`, `mn-train` (default), `mn-backend-openvino`, `mn-lsp` — see `Cargo.toml:2` |
| Toolchain | Rust `1.100.0` (`rust-toolchain.toml`), edition 2021 |
| External deps | `unicode-ident =1.0.22`, `unicode-normalization =0.1.24`, `unicode-script =0.5.8` (workspace-pinned) |
| mn-core source | `crates/mn-core/src/{diagnostics.rs,engine.rs,frontend.rs,lib.rs,shape.rs}` + submodules |
| Rust LOC (crates/) | 66 `.rs` files |
| Mongolia sources | 47 `.mn` files (incl. `std/`, examples, tests) |
| std files | `std/{core,math,nn,tensor}.mn` only (4 modules) |
| `mn-train` trainer | 7-parameter 1→2→1 square model; per-batch source generation + recompile (`model.rs:16`, called per step in `main.rs`) |

## 2. Verified baseline (in this audit)

The user-global Cargo config (`~/.cargo/config.toml`) injects `sccache` wrapper,
`clang -fuse-ld=mold`, `-C target-cpu=native`, `-Zshare-generics=y` (nightly).
Reproducible validation clears it:

```
RUSTFLAGS= RUSTC_WRAPPER= CARGO_TARGET_DIR=/tmp/mn-nexus-sandbox/target \
  cargo test --workspace --locked
```

Result: **all suites pass** (3 ignored: CUDA worker/OpenVINO require external
env; counted as `NOT_EXECUTED` here, not PASS). Isolated sandbox target dir
`~4.4G` under `/tmp/mn-nexus-sandbox/target`. Repo `target/` (4.4G) untouched.

## 3. Feature classification

### 3.1 Implemented & verified (local Linux x86-64, this audit + CURRENT_STATUS)

| Feature | Evidence |
|---|---|
| Bilingual lexer/parser (EN/MN keywords, NFC identifiers, UTF-8 spans) | `frontend/{lexer,parser,ast}.rs`; `C11/C12` suites pass |
| Static checker (`engine::validate`) + reference interpreter | `crates/mn-core/src/engine/{checker,runtime,values}.rs` |
| Static rank-2 tensors `Tensor<f64,[r,c]>`, `@` matmul, elementwise `+,-,*,/`, transpose/sum | `values.rs:232-295`, `tensor.rs`; `C11` 8 tests |
| First-order AD: `grad/jvp/vjp` on pure unary functions, scalar + rank-2 tensors | `engine/autodiff/`, `C12` 6 tests |
| Bounded control flow: `if/else`, bounded `for` over integer seqs, `Each`, recursion, `break/continue` (C02) | `KNOWN_LIMITATIONS.md:17` |
| Bounded generics (1–2 scalar params over `i64/f64/bool/string`), one trait bound | `KNOWN_LIMITATIONS.md:15` |
| C03 records (1–16 same-scalar-type fields) + binary enum, `match` handlers | `KNOWN_LIMITATIONS.md:16` |
| C05-R2 explicit immutable `move`/`шилжүүлэх` for local/parameter strings & rank-2 tensors (MNBC v6 op 37) | `values.rs`, `C05` suite |
| MNBC codec + MNVM + MLIR lowering (bounded acyclic subset) + optional native AOT (LLVM 19.1.7) | `engine/machine/`; `C07/C08` |
| mn-train SGD/Adam/AdamW on 7-param model with transactional updates | `mn-train/src/{model,optim}.rs` |
| LSP framing; OpenVINO host-side backend (bounded) | `mn-lsp`, `mn-backend-openvino` |
| CUDA worker (one-op-per-context, synchronous f64, sm_89): matmul/elementwise/transpose/sum + sanitizer | `C13` (recorded; re-run `NOT_EXECUTED` in this audit) |
| CPU runtime dispatch + strict FP (C10), forced-baseline comparison | `C10_BUILD_VERIFICATION.md` |

### 3.2 Implemented partial (semantics exist but insufficient for NEXUS)

| Area | Gap |
|---|---|
| Tensor system | Rank-2 only, static known dims, `f64` only, no views/strides/broadcast/reshape/slice/gather/scatter/concat (`KNOWN_LIMITATIONS.md:19`) |
| AD | Unary pure functions only; no loops/recursion/effects/mutation/multi-param/higher-order/checkpointing/custom rules (`KNOWN_LIMITATIONS.md:19`) |
| Collections | `i64` sequences/sets/maps only; no generic collections, no `while`, no closures with captures, no `std::io/fs/random/time` (`KNOWN_LIMITATIONS.md:17`) |
| Numerics | `i64`/`f64` only; no `f32`, `u8`, byte vectors, `bf16/f16` (`values.rs:5-22`) |
| Training | Per-batch source-gen + text parse of results (`model.rs:56-99`); checkpoints embed plaintext dataset; 7-float limit (`KNOWN_LIMITATIONS.md:23`) |
| CUDA | One-op-per-context, synchronous pageable transfers, no residency/streams/pools/graphs; f64 only (`KNOWN_LIMITATIONS.md:29`) |
| Shape system | `shape.rs` is a Rust-only equality-obligation stub; source accepts only known dims (`TENSOR_TYPE_SYSTEM.md`) |

### 3.3 Not implemented (NEXUS-blocking)

N-dim/dynamic tensors · general reductions (mean/var/softmax) · embedding/GRU/attention
primitives · `while` loops & general iteration · mutable tensor/vector buffers with
safe views · `f32`/`u8`/`bf16` types · ByteBuffer/typed vectors · parameter trees ·
reusable training graph (compile-once) · persistent CUDA runtime · cuBLAS/cuBLASLt
GEMM · BF16/FP16 mixed precision · hardware detection API · MNMF format ·
streaming dataset engine · NEXUS model (`std/ai/*`) · CPU SIMD kernels · `mn ai` CLI.

## 4. Environment hazards (must not silently alter)

1. **User-global cargo config** injects nightly `rustflags` + sccache + mold. Any
   `target-cpu=native` globally violates §6.1 (portable binary requirement) and
   would mask feature-detection bugs. All NEXUS builds use the isolated env above.
2. **Swap already 14.4/21.9 GiB used** — system under memory pressure; training
   must stream and respect §9 budgets; never rely on swap.
3. **MLIR/OpenVINO toolchains** are external (`/home/arajim/mn-toolchains/...`,
   `/tmp/mn-openvino-2025.4.0/...` per CURRENT_STATUS) — preflight ≠ qualification.

## 5. Shortest sound dependency path to NEXUS Smoke (see NEXUS_IMPLEMENTATION_PLAN.md)

```
N01 numeric types (f32/u8/bf16 storage) → N02 N-dim tensor engine
→ N03 buffer ownership/views → N04 while + collections + std::math/random/io
→ N05 neural primitives (embedding/linear/norm/act/GRU/GQA)
→ N06 reusable AD (multi-input VJP, broadcast/gather grads)
→ N07 compile-once training runtime (parameter buffers in/out, no text)
→ N08/N09 CPU SIMD + persistent CUDA (parallel tracks, CPU first)
→ N11 dataset engine → N12 MNMF → N13 raw-byte baseline → N14 Reflex → N15 Global Core
```

Everything else (router, exact-byte memory, compiler features, quantization,
CUDA graphs, hybrid planner) layers on top of this spine and stays behind flags
until the phase acceptance gate passes.

## 6. Docs reconciled

`AGENTS.md`, `CURRENT_STATUS.md`, `KNOWN_LIMITATIONS.md`, `SPEC.md` (outline read),
`TENSOR_TYPE_SYSTEM.md`, `Cargo.toml`, `rust-toolchain.toml`, `COMPILER_FEATURE_REGISTRY.json`
(skipped — registry not opened this audit; recorded as partially audited),
`GPU_CAPABILITY_MATRIX.md`, `MLIR_TOOLCHAIN_MATRIX.md`, `RELEASE_QUALIFICATION.md`,
`FINDINGS_REGISTER.json`, `SECURITY.md` (named, not opened this audit).
Historical PHASE_*/V1_* docs were not re-verified.
