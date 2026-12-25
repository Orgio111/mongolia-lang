# Mongolia (.mn)

On Linux x86-64 GNU hosts, the optional CPU backend compiles a bounded scalar and matrix subset to standalone ELF executables. Install the feature-enabled compiler and toolchain using [the native build guide](LINKER_INTEGRATION.md).

Mongolia 0.4.0-dev.3 is a bilingual, statically checked language for CPU scalar and positive static rank-2 `f64` tensor programs. C11 qualifies elementwise arithmetic, rectangular matmul, transpose/sum, checked limits, and reference/MNVM/MNBC parity. C12 qualifies first-order pure `grad`, `jvp`, and `vjp` for scalar and static rank-2 matrix functions with analytical, finite-difference, bilingual, and backend parity evidence. It includes a reference interpreter and a bytecode VM. The AD subset remains bounded; higher-order, control-flow/effect, multi-parameter, and dynamic-tensor differentiation are not supported. See [the AD API](AD_API_REFERENCE.md) and [Phase 14 results](PHASE_14_REPORT.md). It also supports local modules, bounded scalar generics, static traits, nominal data types and a small host standard library.

## Build and run

### Stage-0 (Rust seed compiler)
From the repository root, with `rustc`/`cargo` (`1.100.0`) and a native linker available:

```sh
cargo build --workspace --release --locked
cargo run --locked -p mn-cli -- run examples/phase13/mongolian --backend vm
cargo run --locked -p mn-cli -- test examples/phase13/english
```

The first program prints `12` and a transposed matrix. The test project prints `42`.

### Self-hosted bootstrap & Cargo-free install
The zero-libc self-hosted compiler lives under `selfhost/src/`. Build and verify the `Stage-0 -> Stage-1 -> Stage-2 -> Stage-3` fixed point (`sha256(Stage-2) == sha256(Stage-3)`):

```sh
bash scripts/build_stage0.sh
bash scripts/clean_room_build.sh
bash selfhost/verify_independence.sh
```

Install and upgrade with zero Cargo/Rust dependency:

```sh
PREFIX="$HOME/.local" bash scripts/install.sh
bash scripts/test_no_cargo_env.sh
```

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
| Syntax, APIs and CLI | [Language specification](LANGUAGE_SPECIFICATION.md), [standard library](STANDARD_LIBRARY_SPECIFICATION.md), [CLI](CLI_REFERENCE.md) |
| Build or install | [Installation guide](INSTALLATION_GUIDE.md), [Монгол хэлээр эхлэх](docs/GETTING_STARTED_MN.md) |
| Compiler and runtime | [Compiler architecture](COMPILER_ARCHITECTURE.md), [Phase 13 report](PHASE_13_REPORT.md) |
| Results and release status | [Verification](TEST_VERIFICATION_REPORT.md), [C13 device verification](C13_BUILD_VERIFICATION.md), [C12 AD verification](C12_BUILD_VERIFICATION.md), [C11 tensor verification](C11_BUILD_VERIFICATION.md), [C10 CPU verification](C10_BUILD_VERIFICATION.md), [performance](PERFORMANCE_COMPARISON.md), [release gate](V0.2.0_RELEASE_READINESS.md) |
| Scope and evolution | [Known limitations](KNOWN_LIMITATIONS.md), [v3 architecture](UNIFIED_ARCHITECTURE.md), [Phase 16 results](PHASE_16_REPORT.md), [Phase 17 native results](PHASE_17_REPORT.md), [Phase 18 plan](PHASE_18_EXECUTION_PLAN.md) |

The workspace contains mn-core, mn-cli and the optional CPU trainer mn-train. Build from source with `cargo build --release --workspace --locked`. For the training example, optimizer choices and checkpoint replay, see [CPU training](REPRODUCIBLE_TRAINING_EXAMPLE.md) and [release readiness](V0.3_RELEASE_READINESS.md). The std directory ships Mongolia sources embedded in the compiler. The v3.0 roadmap covers AD, native lowering, devices and further library development. The current release target remains in development. Project license is Apache-2.0 OR MIT.

The optional `mlir` Cargo feature enables `mn emit-mlir FILE` for a bounded CPU subset. Existing CUDA and WebGPU workers are optional external device paths; C13 qualifies only strict-f64 CUDA on a named RTX 4050, while current WebGPU execution is blocked when Python `wgpu` is absent. See [C13 device verification](C13_BUILD_VERIFICATION.md), [toolchain setup](MLIR_TOOLCHAIN_MATRIX.md), and [supported MIR operations](MIR_TO_MLIR_LOWERING.md).

Phase 18 native CPU optimization levels, strict floating-point defaults and the optional fused matmul contract are specified in CPU_OPTIMIZATION_SPECIFICATION.md. C10 current CPU evidence is in C10_BUILD_VERIFICATION.md and C10_ACCEPTANCE_DECISION.md; PHASE_18_REPORT.md retains historical phase scope.
