# MLIR toolchain and reproduction

| Configuration | Phase 16 evidence |
| --- | --- |
| Stable Rust 1.100.0, default workspace | Locked debug and release builds on Linux x86-64. No MLIR executable or library is required by the default build or run. |
| Rust feature mlir and Debian LLVM 19.1.7, Linux x86-64 | Verified SSA emission, dialect conversion, CPU runner differential execution, native O0-O3 builds, and kernel checks. |
| Missing mlir-opt or incompatible version | The feature command exits 2 and emits no module. MN_MLIR_OPT selects one trusted executable. |
| Other LLVM versions, host platforms and GPU targets | External tool execution unverified. Hosted Linux job configured; see the local verification report for actual executions. |

The measured Debian amd64 package was `mlir-19-tools 1:19.1.7-3~deb12u1`. Its .deb SHA-256 was `d4ab4c6f869dc441768fc93b2886fc5ad9d13ee016018d1e7dc9e86481e410cb`. The extracted SHA-256 values were `mlir-opt` `bf3599ce2ea9e0c347436972932a613ad374dc0432be2bdca40fcf7ccd81cefa`, `mlir-cpu-runner` `c55b46f9fa4d15a3d471582ddfb741ebdbf528e4a2382d8d7b7f7b30ff74f05e`, `mlir-translate` `ce20d5c1a344e22803ae067f917f6c8a90634fc8ad226a8b5b913f6a08ef1f2b`, `opt` `0b3de0e43ca6b23e5d180aa474ad62aed123f59f2b2e255d4fbc3305fdd1c429`, and `llc` `7006482c27f46971dbf451b06ce1a55a8c97283163cbf286de2bbf0556b7c4f5`. All reported `Debian LLVM version 19.1.7`. The CLI checks the reported upstream version. Resolve tools through a trusted OS package source and review the package copyright file, which identifies Apache-2.0 with LLVM exceptions for the upstream tools and describes component-specific notices. This repository ships Mongolia source and invokes tools installed independently.

From the repository root on a Debian host with the pinned tools, a C linker and the Rust toolchain:

```sh
cargo build --locked --release -p mn-cli --features mlir
export MN_MLIR_TOOLS=/usr/lib/llvm-19/bin
export MN_MLIR_OPT="$MN_MLIR_TOOLS/mlir-opt"
target/release/mn emit-mlir examples/matmul.mn > matmul.mlir
python3 scripts/phase16_mlir.py target/release/mn "$MN_MLIR_TOOLS"
export MN_MLIR_RUNNER_LIB="$PWD/target/libmn16_runner.so"
rustc --edition=2021 --crate-type=cdylib -O tools/mlir/runner.rs -o "$MN_MLIR_RUNNER_LIB"
cargo test --locked -p mn-core --features mlir mlir_cfg_runner_differential -- --ignored
```

The emitted module declares the experimental output/trap interface documented in tools/mlir/runner.rs. A consumer must supply those symbols to execute it. The CPU test loads that adapter explicitly. Native AOT uses the same pinned tool directory; MN_MLIR_OPT may override only mlir-opt for native builds and takes precedence over MN_MLIR_TOOLS. Local qualification on 2026-12-12 passed phase16 with bounded CFG rejection coverage, phase17 native checks including tool override and stdout-failure parity, phase18 kernel checks (3,322 shape/input cases per lane), and the ignored CFG runner differential test. Use Cargo's default build or a separate target directory for the bytecode-only toolchain.
