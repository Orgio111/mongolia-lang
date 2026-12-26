# Mongolia (.mn)

On Linux x86-64 GNU hosts, the optional CPU backend compiles a bounded scalar and matrix subset to standalone ELF executables. Install the feature-enabled compiler and toolchain using [the native build guide](LINKER_INTEGRATION.md).

Mongolia 0.4.0-dev.3 is a bilingual, statically checked language for CPU scalar and positive static rank-2 `f64` tensor programs. C11 qualifies elementwise arithmetic, rectangular matmul, transpose/sum, checked limits, and reference/MNVM/MNBC parity. C12 qualifies first-order pure `grad`, `jvp`, and `vjp` for scalar and static rank-2 matrix functions with analytical, finite-difference, bilingual, and backend parity evidence. It includes a reference interpreter and a bytecode VM. The AD subset remains bounded; higher-order, control-flow/effect, multi-parameter, and dynamic-tensor differentiation are not supported. See [the AD API](AD_API_REFERENCE.md) and [Phase 14 results](PHASE_14_REPORT.md). It also supports local modules, bounded scalar generics, static traits, nominal data types and a small host standard library.

## Build and run

From the extracted repository, with rustup and a native linker available:

```sh
cargo build --workspace --release --locked
cargo run --locked -p mn-cli -- run examples/phase13/mongolian --backend vm
cargo run --locked -p mn-cli -- test examples/phase13/english
```

The first program prints 12 and a transposed matrix. The test project prints 42. Install the CLI using `cargo install --locked --path crates/mn-cli`.

```mn
функц main() {
    let a = [[1.0, 2.0], [3.0, 4.0]];
    хувьсагч б = [[5.0, 6.0], [7.0, 8.0]];
    хэвлэх(a @ б);
}
```

The program prints `[[19.0, 22.0], [43.0, 50.0]]`. English and Mongolian keywords share token, name-resolution, type-checking and execution paths. Source execution defaults to the interpreter. Use `mn build FILE` to create a sibling bytecode image and `mn exec FILE.mnbc` to execute it.

## Where to look

| Need | Reference |
|---|---|
| Syntax, APIs and CLI | [Language specification](LANGUAGE_SPECIFICATION.md), [standard library](STANDARD_LIBRARY_SPECIFICATION.md), [CLI](docs/archive/CLI_REFERENCE.md) |
| Build or install | [Installation guide](INSTALLATION_GUIDE.md), [Монгол хэлээр эхлэх](docs/GETTING_STARTED_MN.md) |
| Compiler and runtime | [Compiler architecture](COMPILER_ARCHITECTURE.md), [Self-hosting](selfhost/), [Audit blueprint](docs/audit/01_FULL_REPOSITORY_AUDIT.md) |
| Results and release status | [Status](STATUS.md), [Build report](BUILD_REPORT.md), [Release qualification](RELEASE_QUALIFICATION.md), [Phase 18 report](PHASE_18_REPORT.md), [Security findings](C18_SECURITY_FINDINGS.md) |
| Scope and evolution | [Known limitations](KNOWN_LIMITATIONS.md), [50-area matrix](EXPANSION_V3_MATRIX.md), [Roadmap](docs/audit/03_MONGOLIA_V1_MASTER_ROADMAP.md) |

The workspace contains `mn-core`, `mn-verify` (interval contracts & bounds-check elimination), `mn-ffi` (C/WIT/Wasm/Python/Rust bindgen), `mn-cache` (canonical HIR SHA-256 cache), `mn-cli` (`mn`), `mn-train` (CPU/GPU trainer), `mn-lsp` (`mn-lsp` and `mn-debug`), and the optional `mn-backend-openvino` adapter, alongside the independent self-hosted compiler under `selfhost/` and the `rust_core/` AVX2/ternary kernel crate. Build from source with `cargo build --release --workspace --locked`. The `std/` directory ships Mongolia sources embedded in the compiler. Project license is Apache-2.0 OR MIT.

The optional `mlir` Cargo feature enables `mn emit-mlir FILE` for a bounded CPU subset (requires LLVM/MLIR 19.1.7 tools on `PATH` for external verification/native builds). Existing CUDA and WebGPU workers are optional external device paths; see [toolchain setup](MLIR_TOOLCHAIN_MATRIX.md) and [CUDA worker notes](tools/cuda/README.md).

Phase 18 native CPU optimization levels, strict floating-point defaults and the optional fused matmul contract are specified in `CPU_OPTIMIZATION_SPECIFICATION.md`. `PHASE_18_REPORT.md` retains historical phase scope.
