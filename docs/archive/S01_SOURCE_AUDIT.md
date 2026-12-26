# S01 — Self-Hosting Source Audit ( Mongolian + English lexical )

**Commit:** `589b1c9117569dd5e32e3303ffea038369a5247c`
**Date:** 2026-12-15

## Audit scope

- Exact commit SHA verified.
- Rust inventory: 83 source files, ~19.5k LOC (non-test), ~4.2k LOC tests.
- .mn inventory: 55 files, ~1.6k LOC (std + examples).
- Workspace crates: mn-core, mn-cli, mn-train, mn-lsp, mn-backend-openvino.

## Critical paths mapped

| Path | File | Role |
|------|------|------|
| Lexer | crates/mn-core/src/frontend/lexer.rs | UTF-8, XID, NFC, spans |
| Parser | crates/mn-core/src/frontend/parser.rs | recursive descent, bilingual |
| AST | crates/mn-core/src/frontend/ast.rs | expressions, types, functions |
| Data types | crates/mn-core/src/frontend/data.rs | scalars, Tensor |
| Builtins | crates/mn-core/src/frontend/builtin.rs | scalar helpers |
| Checker | crates/mn-core/src/engine/checker.rs | type checking, scopes |
| HIR | crates/mn-core/src/engine/hir.rs | lowering of AST |
| MIR/Machine | crates/mn-core/src/engine/machine/* | bytecode lowering, MNVM execution |
| MLIR | crates/mn-core/src/engine/machine/mlir/* | MLIR ops and IR emitter |
| Runtime | crates/mn-core/src/engine/runtime.rs | interpreter entry point |
| Autodiff | crates/mn-core/src/engine/autodiff/* | gradient rules |
| Tensor math | crates/mn-core/src/engine/tensor.rs | rank-2 f64 operations |
| CLI | crates/mn-cli/src/main.rs | `mn` entry, commands |
| Native | crates/mn-cli/src/native/* | LLVM/MLIR stub |
| OpenVINO | crates/mn-backend-openvino/src/* | optional inference backend |

## Resource limits (already enforced)

| Limit | Value | Location |
|-------|-------|----------|
| MAX_SOURCE_BYTES | 1,048,576 | frontend.rs |
| MAX_ELEMENTS (tensor) | 1,000,000 | engine.rs |
| MAX_STEPS | 1,000,000 | engine.rs |
| MAX_DEPTH (call) | 128 | engine.rs |
| Expression nesting | 128 | SPEC.md |
| Token limit | 100,000 | SPEC.md |

## Dependencies summary

Direct Rust dependencies:

- unicode-ident (1.0.22)
- unicode-normalization (0.1.24)
- unicode-script (0.5.8)
- crossbeam-channel (0.5.17), serde_json (1.0.157) — LSP only
- lsp-server 0.7.9 — LSP only

Optional: OpenVINO 2026.5.0, LLVM/MLIR 19.1.7.

## Existing Mongolia source

- std/*.mn: core, math, tensor, nn, hardware, ai/*
- examples/*.mn: scalar, functions, matmul, conversions, mixed_syntax, phase13/14/15 samples
- benchmarks/data/*.mn: frontend, matmul

## Key observations

1. Rust compiler is modular by design: frontend (lexer/parser/AST) cleanly separated from engine (checker/HIR/MIR/machine).
2. Language is currently v0.1 subset + extensions C02–C08, N04.
3. Standard library is thin (~1k lines) and not yet feature-complete for compiler needs.
4. Dependency graph is small and well-contained.
5. Existing unsafe code is confined to SIMD and FFI layers.
6. Stage 0 Rust compiler is well-tested (cargo test green at this commit).

## Gaps to be closed (for S02)

- formalism of MBP-1 bootstrap profile
- mutable arrays / dynamic vector
- ordered map / symbol table
- Option/Result pattern
- module import / pub
- allocator shim
- file IO
- CLI args / exit code handling

See MN_LANGUAGE_BOOTSTRAP_GAPS.md for detail.

## Verdict

S01 audit complete. Proceed to S02 (Bootstrap Language Profile design) after review.
