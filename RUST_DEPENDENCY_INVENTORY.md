# Rust Dependency Inventory (S01)

**Commit:** `589b1c9117569dd5e32e3303ffea038369a5247c`

## Direct workspace dependencies (Cargo.toml)

| Crate | Version | Purpose | Feature-gated |
|-------|---------|---------|---------------|
| unicode-ident | 1.0.22 | XID_Start/Continue | No |
| unicode-normalization | 0.1.24 | NFC normalization | No |
| unicode-script | 0.5.8 | Script detection (Latin/Cyrillic) | No |
| crossbeam-channel | 0.5.17 | LSP async messaging | mn-lsp only |
| serde_json | 1.0.157 | LSP JSON-RPC | mn-lsp only |
| lsp-server | 0.7.9 | LSP framework | mn-lsp only |
| openvino | (system) | Inference backend | mn-backend-openvino `sdk` |
| mlir-sys | (LLVM 19) | MLIR C API | mn-cli `mlir`, mn-core `mlir` |

## Transitive dependencies (selected, from Cargo.lock)

| Category | Crates | Note |
|----------|--------|------|
| Unicode | unicode-ident, unicode-normalization, unicode-script, unicode-general-category, unicode-bidi, unicode-properties | Locked versions |
| Serialization | serde, serde_derive, serde_json, itoa, ryu | LSP only |
| Concurrency | crossbeam-utils, crossbeam-channel, crossbeam-epoch | LSP only |
| LSP | lsp-types, lsp-server, url, tower-lsp (absent) | LSP only |
| Testing | pretty_assertions, insta (dev) | dev-dependencies |
| Fuzzing | arbitrary, libfuzzer-sys (dev) | fuzz crate |

## Native/system dependencies

| Dependency | Required by | License |
|------------|-------------|---------|
| LLVM/MLIR 19.1.7 | mn-core `mlir`, mn-cli `mlir` | Apache-2.0 |
| clang | mn-core `mlir` (linker) | Apache-2.0 |
| mold | Workspace linker (Cargo config) | MIT |
| sccache | Workspace wrapper (Cargo config) | Apache-2.0 |
| OpenVINO 2026.5.0 | mn-backend-openvino `sdk` | Apache-2.0 |
| CUDA 13.5 / NVRTC | mn-core CUDA tests (optional) | Proprietary |
| libc / libm | All (platform) | MIT/BSD |

## Development toolchain (not runtime deps)

| Tool | Version | Purpose |
|------|---------|---------|
| rustc | 1.100.0 (pinned) | Compiler |
| cargo | 1.100.0 | Build |
| rustfmt | 1.100.0 | Formatting |
| clippy | 1.100.0 | Linting |
| cargo-audit | 0.22.1 | Advisory scan |
| cargo-fuzz | 0.12 | Fuzzing |
| cargo-miri | 1.100.0 | UB detection |
| cargo-nextest | 0.9 | Test runner |
| cargo-deny | 0.14 | Policy |
| cargo-llvm-cov | 0.6 | Coverage |
| cargo-geiger | 0.12 | Unsafe inventory |

## Dependency classification for bootstrap

| Dependency | Can eliminate? | How |
|------------|----------------|-----|
| unicode-* | Yes | Port identifier policy to .mn (pure algorithm) |
| crossbeam/serde/lsp-server | Yes | LSP not required for self-hosted compiler |
| openvino | Yes | Optional backend, not compiler core |
| mlir-sys / LLVM C API | Partially | Keep C API; emit C/MLIR IR from .mn, link with clang |
| libc/libm | No | Platform C library, allowed |
| sccache/mold | No | Build acceleration, not runtime |

## Verdict

**Mandatory non-Rust deps after bootstrap:** libc, libm, C compiler (clang/gcc), LLVM/MLIR C libraries (if using MLIR backend), dynamic linker. All crates.io dependencies can be removed from the self-hosted build graph.
