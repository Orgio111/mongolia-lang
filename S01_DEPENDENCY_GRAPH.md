# S01 — Dependency Graph (bootstrap-relevant)

**Commit:** `589b1c9117569dd5e32e3303ffea038369a5247c`

## Crate dependency graph

```
crates/mn-core
  └─ deps: unicode-ident, unicode-normalization, unicode-script
  └─ features: mlir → mlir-sys (optional)

crates/mn-cli
  └─ deps: mn-core (path)
  └─ features: mlir → mn-core/mlir → mlir-sys (optional)

crates/mn-lsp
  └─ deps: mn-core (path), crossbeam-channel, serde_json, lsp-server

crates/mn-train
  └─ deps: mn-core (path)

crates/mn-backend-openvino
  └─ features: sdk → openvino system lib (optional)
```

## Bootstrap subgraph (compiler only)

```
mn-core ─► unicode-* (identifier/NFC policy) ─► replaceable by .mn implementation
mn-core ─► mlir-sys (feature-gated) ─► replaceable by C emission backend
mn-cli ─► mn-core ─► std alloc Vec/String/HashMap/Option/Result ─► must exist in .mn runtime
```

## Non-bootstrap crates (can remain external / optional)

- mn-lsp — LSP server, not needed for compiler self-hosting.
- mn-train — training pipeline, not needed for compiler self-hosting.
- mn-backend-openvino — optional inference backend.
- Fuzz harness / benchmarks — dev tooling only.

## Dependency removal plan

| Dependency | Remove after | How |
|------------|--------------|-----|
| unicode-ident / unicode-normalization / unicode-script | S02+S03 (identifier/NFC ported) | .mn UTF-8 lexer implements XID/NFC |
| mlir-sys | S08 (C-emission backend) | .mn emits portable C instead of LLVM IR |
| crossbeam-channel / serde_json / lsp-server | Never required for bootstrap | Keep in mn-lsp feature only |
| openvino | Never required for bootstrap | Keep feature-gated |

## Verdict

Bootstrap requires only `std` alloc primitives from Rust side; everything else can be dropped after Stage 2.
