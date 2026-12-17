# Mongolia NEXUS — model card (reference artifact)

**Status: research reference, NOT a trained production model.**

| Field | Value |
|---|---|
| Architecture | `mongolia-nexus/0.1` (MNMF v1) |
| Trainable artifacts | 11-parameter scalar reference (`mn-train nexus-train`); vector Nano trainer (`mn-train nano-train`, tiny/smoke/nano configs) |
| Input | raw bytes, 264-id alphabet (256 bytes + 8 control ids) |
| Local/global | GRU reflex fold + fixed-patch decayed context (`std::ai`) |
| Training | AdamW, central finite-difference gradients of the exact Mongolia forward; corpus ≤1 MiB as literals |
| Backends | interpreter (compile-once) / VM (per-batch source) |
| Quantization | INT8 per-row, INT4 packed, INT8 group-wise, ternary (weight-only, `mn-train quantize`/`eval-quant`) |
| Export | portable MNMF v1 (`mn-train export`); no hardware-specific payload |

## Intended use

Compiler/runtime research and correctness skeletons (causality,
checkpoint/resume, quantization accounting) on the i5-13420H +
RTX 4050 target. Generating text with `mn-train nexus-generate` is a
deterministic reference decode, not a quality claim.

## Limitations (blocking for any production claim)

- No trained ~11M-parameter Nano exists; do not cite quality numbers. Only a two-step 11,556,360-parameter CPU replay smoke was measured; its architecture is GRU + scalar decayed context, not a Transformer.
- CPU training (scalar reference f64; Nano trainer FP32 master weights with BF16-rounded forward). CUDA BF16/FP16 storage-precision parity verified on RTX 4050 sm_89 locally; no Tensor-Core training, no device residency across ops.
- Language limits: static rank-2 tensors, no closures, i64-only
  collections, MLIR rejects `while`/mutation (see
  `KNOWN_LIMITATIONS.md`).

## Reproduce

```bash
cargo build --workspace --locked
mn-train nexus-train data.txt model.mn --steps 20
mn-train eval-quant model.mn data.txt --scheme int4
mn-train nexus-generate model.mn "hello" --bytes 8
mn-train nano-train data.txt nano.mn --size smoke --steps 60
mn-train nano-generate nano.mn "hello " --bytes 16
```

## Local qualification fixtures (not distributed)

Synthetic input `abababab`, no external corpus, seed 1, batch one, default AdamW rate 0.001. On i5-13420H, the GRU Nano CPU trainer with BF16-rounded weights completed two updates (one preliminary release run: 2.1918 seconds including CLI and checkpoint); training-input evaluation loss 5.0292344. `1+1` replay matched the uninterrupted 277353192-byte checkpoint. This tests mechanics, not linguistic capability. No validation set or safety evaluation. Do not deploy these fixtures.

The separate binary bigram student has two logits. Its MNMF file includes the supplied sequence, mask and teacher values: use only non-sensitive authorized fixtures. The adapter experiment trains eight scalars on a deterministic 4×4 target; the base is identified by recipe version, mode and ID. `nf4` packs 16 codes into 8 bytes plus an 8-byte scale, then expands them for f64 execution. No process-memory savings or full QLoRA are claimed. See `scripts/release/nexus-smoke.sh` for exact commands.
