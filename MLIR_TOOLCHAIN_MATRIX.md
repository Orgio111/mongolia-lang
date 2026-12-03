# MLIR toolchain and reproduction

| Configuration | Phase 16 evidence |
| --- | --- |
| Stable Rust 1.100.0, default workspace | Locked debug and release builds on Linux x86-64. No MLIR executable or library is required by the default build or run. |
| Rust feature mlir and Debian LLVM 19.1.7, Linux x86-64 | Verified SSA emission, dialect conversion and CPU runner differential execution. |
| Missing mlir-opt or incompatible version | The feature command exits 2 and emits no module. MN_MLIR_OPT selects one trusted executable. |
| Other LLVM versions, host platforms and GPU targets | External tool execution unverified. Hosted Linux job configured; see the local verification report for actual executions. |

The measured Debian amd64 package was mlir-19-tools 1:19.1.7-3+b1. Its .deb SHA-256 was 9bf659b3f468ce49e4c2257470ad510a3019c55127ba0fa34287e488358ecb4b. The SHA-256 values of mlir-opt and mlir-cpu-runner were c99c610bb8a03bf15592b6fd8429c6995c7d6064d7286e70640614bbddfb435f and e195b33b46ac6a759fbd9b394894bcb295142e30bfdf63c2bddb72b14253f1c8. The CLI checks the reported upstream version. Resolve tools through a trusted OS package source and review the package copyright file, which identifies Apache-2.0 with LLVM exceptions for the upstream tools and describes component-specific notices. This repository ships Mongolia source and invokes tools installed independently.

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

The emitted module declares the experimental output/trap interface documented in tools/mlir/runner.rs. A consumer must supply those symbols to execute it. The CPU test loads that adapter explicitly. Use Cargo's default build or a separate target directory for the bytecode-only toolchain.
