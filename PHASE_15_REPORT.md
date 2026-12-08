# Phase 15 · CPU training

The phase-15-training branch adds Mongolia 0.3.0-dev.2 to Phase 14 commit 502a6627f6239d2cbe16bcba539648435a355592. The local Linux training gate passed. The public release decision remains open.

The library in std/nn.mn defines a scalar affine operation, square activation, squared error and a two-layer MLP. The parameter column has seven binary64 entries. Each batch goes through Mongolia's existing frontend and grad transformation. The optional host executable owns batching, SGD, Adam, AdamW and checkpoint I/O. The two execution backends share the same Mongolia program. Compiler changes register the bundled source module. The trainer adds no registry dependency or MNBC opcode.

On the eight-row fixture both backends reached an MSE of 0.0296568900058 from 0.579450013591 after 24 Adam updates. Resuming halfway on the other backend produced the same checkpoint bytes as uninterrupted training. The independent numerical oracle checked each parameter after each of six updates per backend and optimizer. See [the reproducible run](REPRODUCIBLE_TRAINING_EXAMPLE.md), [test evidence](TEST_VERIFICATION_REPORT.md) and [measurements](PERFORMANCE_COMPARISON.md).

## Review and rollback

Review the parent-to-branch diff with `git diff 502a6627f6239d2cbe16bcba539648435a355592..phase-15-training`. The main implementation is in crates/mn-train, std/nn.mn and the frontend's embedded module table. The examples, acceptance runner, benchmarks and release inventory accompany it. To reproduce Phase 14, build the parent in a separate checkout. Keep MNTR checkpoints with a compatible trainer. Existing Mongolia binaries can continue using the Phase 14 frontend and wire format.

Phase 16 starts with a bounded MLIR experiment. [Release readiness](V0.3_RELEASE_READINESS.md) records the open distribution gates.
