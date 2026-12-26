# N25 — experimental CPU qualification

Two separate experiments, not a reproduction of BitNet b1.58 or a trained Nano.

## Native binary predictor

`import std::ai::bitlinear as b; fn main(){print(b::tiny_loss(8));}`

Two causal taps predict the next bit on `0011001100`. Symmetric absmax activation codes in [-127,127], absmean ternary weights, binary cross entropy and identity STE SGD execute in Mongolia. BCE at steps 0, 1, 8: 0.7058249638162599, 0.6737926401686309, 0.49880857718832144. This is training loss, not validation quality. No Transformer, 264-way decoder or native model checkpoint here.

## Scalar checkpoint replay

Run `mn-train qat INPUT OUTPUT DATA --scheme ternary --group 4 --warmup 2 --clip 0.01 --steps 30 --rate 0.05`. Resume by using OUTPUT as input with identical flags except step count. Warmup uses the absolute AdamW step. `qat/config` holds version 1, scheme (1 int8, 2 int4, 3 int8g, 4 ternary), group, warmup and global L2 clip. Untagged inputs are accepted as initial states. Repeat data, rate and backend manually: these are not bound to the checkpoint. Documents are concatenated; use one document for isolation. Master weights and moments are stored, not packed codes. No shared QAT scratch directory is used.

`grouped_ternary_resume` uses seed 11 and two toy documents; loss 0.22779422105674732 → 0.041613654137584985. Full and 1+29 runs produced identical MNMF bytes. Separate CLI smoke: 4 vs 2+2 identical. `quantize` and `eval-quant` require the same explicit group; default 1 preserves scalar scales. Flat groups can cross rows. Minimum scale is the least positive f32. Half ties round away from zero. Clipped fraction counts rounded magnitudes above one. `quant/ternary` records version, effective group, negative/zero/positive and clipped counts.

11 weights, group 4: 3 code bytes plus 12 scale bytes vs 44 dense f32 bytes, excluding container and allocator overhead. Actual dequantized MNMF export: 846 bytes, not compressed. Direct packed CPU matvec does not unpack a dense weight buffer. No speedup, hardware low-bit acceleration or full research equivalence claimed.

## Multi-document causal byte BitLM

`bitlm train DATA STEPS OUT [--rate R] | resume DATA IN STEPS OUT [--rate R] | eval DATA IN`

The forward model is the native `std::ai::bitlm` module (`logits`/`update`, 264 classes x 16 features, ternary-packed weights, 264-way cross-entropy). Rust only orchestrates; the arithmetic is Mongolia source run through `engine::validate`/`CheckedProgram::call`.

Corpus loading uses `ByteDataset::load(path, Some(b'\n'))`: documents are split on newlines, exact duplicates dropped, and a CRC-32 checksum computed over the unique documents. The checkpoint (MNMF `mn-bitlm/trigram/v1`) stores `step`, `data/cursor`, `data/offset`, `corpus/checksum`, `config/rate`, `tokens` and `master`.

Binding and isolation:

- **Corpus binding**: `resume` rejects a checkpoint whose `corpus/checksum` differs from the current data (`BitLM resume corpus checksum mismatch`). `eval` on held-out data is allowed and skips the binding check.
- **Config binding**: `resume` rejects a mismatched `--rate` (`BitLM resume config rate mismatch`). `--rate` scales the update gradient.
- **Replay verification**: on a bound corpus the trainer replays from zero weights at the first window for `step` iterations and requires byte-identical MNMF output, reproducing both the weights and the `data/cursor`/`data/offset` position.
- **Document isolation**: every batch is a slice of a single document (`make_batch_from_documents` never crosses a boundary). `first_position`/`next_position` skip documents shorter than 3 bytes and wrap across the corpus; `advance` moves the cursor/offset one byte per step, so training visits all documents and resume continues where it stopped. A corpus with no document of at least 3 bytes is rejected (`no document with at least 3 bytes`).

CLI smoke (built `target/debug/mn-train`): two documents `0011001100`/`1100110011`, `train 2` -> `initial_loss=5.575949103 loss=0.337804964`; `resume 1` -> `0.337804964 -> 0.299149643`; `eval` on training data -> `0.337804964`; `eval` on `heldout` -> `5.579425618` (allowed); `resume` on `heldout` -> `BitLM resume corpus checksum mismatch` (exit 1); `train 20` -> `loss=0.149499500`.

Unit tests in `bitlm.rs`: `causal_packed_projection`, `loss_replay_and_tamper`, `multi_document_training`, `config_binding`, `documents_are_isolated_and_visited`, `training_advances_through_all_documents` (6 total).

## Reproduce

- `cargo test --locked -p mn-core --lib simd::tests` (16 passed)
- `cargo test --locked -p mn-core --test n25_bitlinear -- --nocapture` (5 passed)
- `cargo test --locked -p mn-train -- bitlm --nocapture` (6 passed)
- `cargo test --locked -p mn-train -- --include-ignored` (78 passed)
- `cargo test --workspace --locked -- --include-ignored` (all green, 0 failures)
- `cargo fmt --all -- --check` and `cargo clippy -p mn-train --all-targets -- -D warnings` passed.
