# Mongolia Language (`.mn`) v1.0.0

**Mongolia** is a bilingual (English & Mongolian Cyrillic NFC) compiled systems and AI programming language featuring first-class static/dynamic tensors, forward/reverse automatic differentiation, a zero-libc self-hosted compiler, multi-level HIR/SSA/Tensor IR (`mn-ir`), LLVM/MLIR/AOT/W^X JIT backends, GPU/BitNet/Transformer engine (`mn-gpu`, `mn-ai`), and a zero-dependency package manager with Ed25519 signing (`mn-pkg`).

## Quickstart

```bash
# Cargo-free install
bash scripts/install.sh
mn --version

# Check & run across interpreter, bytecode VM, W^X JIT, and AOT native
mn check app.mn
mn run app.mn --backend interpreter
mn run app.mn --backend vm
mn run app.mn --jit
mn build app.mn --release -o app && ./app
```

## Bilingual Syntax (One Canonical Token Path)

```mn
fn main() {
    let a: i64 = 19;
    let b: i64 = 23;
    print(a + b);
}
```

```mn
функц main() {
    хувьсагч а: бүхэл64 = 19;
    хувьсагч б: бүхэл64 = 23;
    хэвлэх(а + б);
}
```

## CLI Overview
- **Execute & Build:** `mn run`, `mn build [--emit=hir|ssa|tir|llvm|mlir] [--release] [--static-lib|--shared-lib] [-g]`, `mn compile`, `mn exec`, `mn verify`, `mn disasm`, `mn self-update`
- **Quality & Docs:** `mn check`, `mn test`, `mn fmt [--check|--to-mn|--to-en]`, `mn lint [--json]`, `mn doc [--format md|html]`, `mn bench [--json]`, `mn profile [--json]`
- **AI & GPU:** `mn ai train-demo [--steps N]`, `mn ai bitnet-bench`, `mn ai ddp-verify`, `mn ai hardware [--json]`, `mn ai devices`
- **Packages & Security:** `mn pkg init|add|remove|update|build [--workspace]|publish --local DIR [--sign KEY]|verify [--pubkey PUB]`, `mn release keygen|sign|verify|sbom [--format spdx|cyclonedx|slsa]`
- **Interop:** `mn bindgen FILE [--c|--wit|--wasm|--python|--rust|--all] [-o OUT]`
- **IDE / Debug:** `mn-lsp` (stdio LSP), `mn-dap` (stdio DAP), `mn-debug`, VS Code extension scaffold in `editors/vscode/`

## Self-Hosting & Reproducibility Verification

```bash
bash selfhost/verify_independence.sh
bash scripts/clean_room_build.sh
bash scripts/test_no_cargo_env.sh
python3 scripts/release/build_v1_release.py --verify-reproducible
bash scripts/qualify_v1.sh
```

## Documentation
- [Getting Started](docs/GETTING_STARTED.md)
- [Normative Specification v1.0.0](docs/SPEC_v1.0.md)
- [Compatibility & Stability Guarantees](docs/COMPATIBILITY.md)
- [Compiler Architecture (v1.0.0)](docs/COMPILER_ARCHITECTURE.md)
- [GPU Performance Guide](docs/GPU_GUIDE.md)
- [AI Engine Guide](docs/AI_ENGINE_GUIDE.md)
- [Ecosystem Guide](docs/ECOSYSTEM_GUIDE.md)
- [Release Notes v1.0.0](docs/RELEASE_NOTES_v1.0.md)
- [Security Policy](SECURITY.md)
- [Agent Reference (`llms.txt`)](llms.txt)
- [Known Host Constraints (`docs/ISSUES.md`)](docs/ISSUES.md)

## License
Dual-licensed under `MIT OR Apache-2.0`. See [LICENSE](LICENSE), [LICENSE-MIT](LICENSE-MIT), and [LICENSE-APACHE](LICENSE-APACHE).
