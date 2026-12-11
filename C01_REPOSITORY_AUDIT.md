# C01 Repository Auditrajim4.


**Phase:** C01 — Repository Recovery and Baseline
**Decision scope:** Source audit, implementation inventory, baseline verification, and recovery planning only
**Audit date:** 2026-12-10
**Repository:** `Orgio111/mongolia-lang`
**Remote:** `git@github.com:Orgio111/mongolia-lang.git`
**Branch:** `security-remediation-20261209`
**Historical baseline HEAD:** `3c8a983b567bda4c64bf8bc84446d613f638cf09`
**Historical HEAD subject:** `Harden local qualification and OpenVINO concurrency`

## Current remediation note

Current default workspace validation is clean on local Linux x86-64. The OpenVINO SDK, verified `mlir-opt` toolchain, and `cargo-audit` are unavailable in this environment; earlier optional-toolchain and advisory results are historical evidence only. Current source changes add OpenVINO cancellation/session/cache controls and remove production `expect` paths from the MLIR driver.

## 1. Executive result

C01 establishes a reproducible local baseline for the current repository. The default workspace builds, release builds, tests, formatting check, and strict Clippy check pass on the observed Linux x86-64 environment. The optional OpenVINO SDK and MLIR paths are also qualified when their externally installed toolchains are supplied.

The repository is **not** a complete general-purpose compiler. The authoritative implementation is a bounded, statically checked scalar and rank-2 tensor language with immutable bindings, functions, a reference interpreter, a bounded MNVM/MNBC path, selected optional MLIR/native paths, and an optional OpenVINO integration. The broad compiler-completion prompt describes future scope and must not be read as evidence that those features are already implemented.

C01 did not implement C02 language semantics. No source rewrite, merge, tag, or push was performed as part of this phase. The release gate remains **HOLD** because signing/provenance, hosted CI, cross-platform qualification, and other documented residual gates are not complete.

## 2. Repository snapshot

| Item | Observed value |
|---|---|
| Package/workspace version | `0.4.0-dev.3` |
| Rust edition | 2021 |
| License | MIT OR Apache-2.0 |
| Rust toolchain file | `rust-toolchain.toml` requests `1.100.0` |
| Effective toolchain in current pinned commands | `rustc 1.100.0`, `cargo 1.100.0` |
| Host | Linux x86-64, CachyOS, glibc 2.44 |
| Installed/check targets | Host plus `aarch64-unknown-linux-gnu`, `wasm32-wasip1`, `x86_64-pc-windows-gnu`, `x86_64-apple-darwin`, `aarch64-apple-darwin` |
| Git tags | None observed during reconnaissance |
| Initial worktree | Clean |
| Current source status | No merge conflict markers in tracked source files |

The stale rustup override was cleared and the current repository commands use the declared `1.100.0` toolchain. The user's global Cargo config still injects nightly-only flags, so stable validation uses isolated HOME/Cargo configuration. This local environment issue is documented; it is not silently treated as a CI/release guarantee.

## 3. Workspace inventory

`Cargo.toml` declares these workspace members:

- `crates/mn-core`
- `crates/mn-cli`
- `crates/mn-train`
- `crates/mn-backend-openvino`
- `crates/mn-lsp`

Default members are:

- `crates/mn-core`
- `crates/mn-cli`
- `crates/mn-train`

All five packages reported version `0.4.0-dev.3` through `cargo metadata --locked --no-deps --format-version 1`.

## 4. Actual architecture

The live dependency direction is:

```text
mn-cli -> mn-core -> unicode-ident / unicode-normalization / unicode-script
```

The implemented responsibilities are:

| Component | Actual responsibility | Evidence |
|---|---|---|
| `mn-core` | Tokens, UTF-8 spans, AST, structural types, validation, HIR checks, runtime execution, bytecode/MNBC support, bounded tensor and AD paths | `crates/mn-core/src/frontend/`, `crates/mn-core/src/engine/` |
| `mn-cli` | File I/O, UTF-8 decoding, CLI command handling, diagnostics rendering, process exit, optional MLIR/native drivers | `crates/mn-cli/src/` |
| `mn-train` | Bounded CPU training/example support | `crates/mn-train/src/` |
| `mn-backend-openvino` | Optional OpenVINO C SDK bridge and runtime validation | `crates/mn-backend-openvino/src/`, `build.rs`, `bridge.c` |
| `mn-lsp` | Bounded language-server/debug tooling path | `crates/mn-lsp/src/` |

The AST/reference execution path remains the differential oracle during migration. The architecture documents describe HIR, MIR, SSA, native, GPU, package, ownership, and other future layers, but their presence in documentation does not establish complete implementation.

## 5. Source implementation inventory

### Frontend

- Lexer: `crates/mn-core/src/frontend/lexer.rs`
- Parser: `crates/mn-core/src/frontend/parser.rs`
- AST and source structures: `crates/mn-core/src/frontend/ast.rs`, `items.rs`, `data.rs`, `nominal.rs`
- Project/module source handling: `crates/mn-core/src/frontend/project.rs`
- Bilingual aliases, NFC normalization, XID checks, source limits, spans, nested comments, and selected confusable checks are implemented for the documented subset.
- Parser limits include expression-entry and nesting bounds. General loop bodies, general closures, arbitrary ADTs, and full Unicode UTS39 policy are not implemented.

### Semantic analysis and runtime

- Checker: `crates/mn-core/src/engine/checker.rs`
- HIR: `crates/mn-core/src/engine/hir.rs`
- Reference runtime: `crates/mn-core/src/engine/runtime.rs`
- Tensor operations: `crates/mn-core/src/engine/tensor.rs`
- Values and builtins: `crates/mn-core/src/engine/values.rs`, `builtins.rs`
- The checker performs whole-program validation, checked scalar arithmetic/casts, bounded collections and nominal data checks, rank-2 shape checking, and selected AD validation.
- Runtime execution uses fresh frames, depth/fuel limits, checked allocation paths, and buffered output. It is not a process sandbox or whole-process memory limit.

### Bytecode and VM

The `crates/mn-core/src/engine/machine/` tree contains MIR lowering, typed instruction metadata, codec, verifier, executor, and MLIR support. This is a real bounded MNBC/MNVM path, but not a general VM for all features listed in the completion prompt.

### Optional backends

- MLIR/native driver: `crates/mn-cli/src/mlir.rs`, `crates/mn-cli/src/native/`, and `crates/mn-core/src/engine/machine/mlir/`
- OpenVINO: `crates/mn-backend-openvino/`

The MLIR/native path is qualified only for its bounded Linux x86-64 CPU subset. OpenVINO is optional and requires an external SDK installation; local conformance plus the in-process request cap does not qualify every GPU, NPU, cancellation, persistent-session, cache-concurrency, or distributed-service claim.

## 6. Language contract boundary

`SPEC.md` is the normative foundation for the v0.1 subset. It documents:

- UTF-8 source, NFC identifiers, Unicode XID rules, and bilingual keyword aliases.
- `i64`, `f64`, `bool`, `string`, `unit`, and static rank-2 `Tensor<f64,[M,N]>`.
- Immutable `let`, functions, direct calls, `print`, `return`, expression statements, scalar operations, elementwise tensor operations, and matmul.
- Checked integer arithmetic and bounded execution/allocation/output budgets.
- Stable CLI commands `run`, `check`, `init`, `help`, and `version`.

The repository also contains development paths for local project/module behavior, bounded generics/traits/nominal data, first-order AD, MNBC/MNVM, MLIR, native CPU output, LSP, and training. Those paths have narrower acceptance boundaries than the universal completion prompt.

Not implemented as a complete stable language contract include general mutable semantics, ownership/borrowing, arbitrary structs/enums, unrestricted generics/traits, general collections, dynamic N-dimensional tensors, general AD, async/concurrency, a general native compiler, GPU hardware execution, a stable public ABI, and a package registry/resolver.

## 7. External toolchain inventory

### OpenVINO (historical qualification)

The local qualified SDK was:

```text
OPENVINO_ROOT=/tmp/mn-openvino-2025.4.0/root/openvino
```

Required files:

```text
$OPENVINO_ROOT/include/openvino/c/openvino.h
$OPENVINO_ROOT/libs/libopenvino_c.so.2540
```

The SDK is not part of the repository. With `OPENVINO_ROOT` and the required `LD_LIBRARY_PATH`, the SDK feature tests and the recorded conformance suite pass. Without it, enabling all workspace features stops in `crates/mn-backend-openvino/build.rs` with the expected environment diagnostic.

### MLIR/LLVM (historical qualification)

The local qualified tools were:

```text
MN_MLIR_TOOLS=/tmp/mn-llvm-19.1.7/bin
MN_MLIR_OPT=/tmp/mn-llvm-19.1.7/bin/mlir-opt
```

The tools report Debian LLVM/MLIR `19.1.7`. They are external to the repository. The default workspace does not require them. The optional MLIR/native commands require the tool directory and its runtime libraries.

Therefore, “OpenVINO SDK missing” and “mlir-opt missing” are environment-dependent optional-path blockers, not evidence that the default compiler source is broken. They should remain explicit prerequisites in setup and CI documentation.

## 8. Historical and documentation reconciliation

The following documents contain historical snapshots or claims that do not fully describe HEAD:

| Document | C01 observation | Action |
|---|---|---|
| `STATUS.md` | Multiple historical status sections and branch-era claims | Preserve history; use current source and C01 matrix for present status |
| `IMPLEMENTATION_STATUS.md` | Says v0.1.1 and lists later components as planned | Treat as historical; do not use as current inventory |
| `EXPANSION_V3_MATRIX.md` | Contains old MLIR/native and Cargo claims | Reconcile in a later documentation pass; do not erase historical records |
| `V1_RELEASE_READINESS.md` | Contains unavailable-tool observations superseded by local qualification | Keep as historical evidence; current gate remains in release/security docs |
| `KNOWN_LIMITATIONS.md` | Its opening Phase 25 paragraph was stale relative to current local toolchain evidence | Marked historical and linked current C01/release evidence |
| `UNIFIED_ARCHITECTURE.md` | Previously labeled OpenVINO as planned | Updated to optional implemented backend with bounded local conformance and residual hardware/service gates |
| `TEST_VERIFICATION_REPORT.md` | Mixes historical phase results with current claims | Treat individual command evidence as dated, not as an evergreen pass |
| `LANGUAGE_SPECIFICATION.md` | Contains proposed/extended grammar alongside implementation notes | Use `SPEC.md` plus actual source for the current bounded contract |

C01 preserves dated reports for provenance. Current pinned build/audit evidence and the remediation changes are recorded in `C01_BUILD_VERIFICATION.md`, `C01_SECURITY_FINDINGS.md`, and `RELEASE_QUALIFICATION.md`; those documents are the current baseline index.

## 9. Recovery findings

- `Cargo.toml` parsed and workspace metadata succeeded under `--locked`.
- `Cargo.lock` is usable for locked builds; no blind lockfile regeneration was performed.
- `git grep` found no tracked merge conflict markers in source/configuration files. The broad filesystem matches were intentional fuzz-corpus/license text.
- The current worktree was clean before C01 documentation generation.
- No missing source module was fabricated and no empty backend crate was created.

## 10. C01 boundary and next phase

C01 is a baseline and inventory phase. It does not authorize implementation of loops, closures, ownership, general data types, or any other C02+ feature. `C02_EXECUTION_PLAN.md` defines the proposed next scope and explicitly waits for authorization.

The current release recommendation remains:

```text
RELEASE GATE: HOLD
```

Primary remaining release blockers are artifact signing/provenance authorization, hosted CI and runtime qualification, physical GPU/NPU evidence, and the documented native-backend residual scope. Local cross-target compile checks and advisory scans do not close these gates.
