# Phase 15 CPU training runtime

mn-train is a separate, optional workspace binary. mn retains its Phase 14 commands. The trainer uses the Mongolia frontend, differentiation transform and execution backend for forward loss and batch gradients. Rust owns initialization, optimizer state, scheduling and bounded file I/O. No Python runtime is required.

Train reads a two-column dataset and initializes seven binary64 parameters. Each step evaluates one mini-batch against the same parameters, starts with a fresh gradient, and applies one atomic optimizer update. Eval computes only forward loss. Full-dataset reporting combines chunk means weighted by row count. Eval never updates parameters, moments or step. The square activation is deterministic in both modes. Resume loads the saved dataset, batch size, optimizer and step before selecting the next batch. Each command writes the final metric only after successful execution. Save uses a new destination.

| Command | Arguments |
|---|---|
| train | DATA OUTPUT [--steps N] [--batch N] [--seed N] [--optimizer sgd/adam/adamw] [--rate R] [--backend interpreter/vm] |
| resume | INPUT OUTPUT [--steps N] [--backend interpreter/vm] |
| eval | MODEL DATA [--backend interpreter/vm] |
| inspect | MODEL |

Defaults are 1 additional step, batch size 2, seed 42, Adam at 0.01 and the interpreter. Zero steps gives a reproducible initial or copied state. A positive rate up to 1.0 is required. The persisted step count is capped at one million. Successful commands exit 0, invalid arguments exit 2 and data, model or execution errors exit 1. The output loss is mean squared error. Inspect prints the seven parameters in model order.
