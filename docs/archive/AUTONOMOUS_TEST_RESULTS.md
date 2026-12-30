# AUTONOMOUS TEST RESULTS

## 1. Final Workspace & Verification Gate Summary

| Suite / Gate | Command | Result | Details |
|---|---|---|---|
| Formatting | `cargo fmt --all -- --check` | PASS | 0 diffs across all workspace crates and tests |
| Static Analysis | `cargo clippy --locked --workspace --all-targets -- -D warnings` | PASS | 0 warnings across `mn-core`, `mn-cli`, `mn-lsp`, `mn-train`, `mn-backend-openvino` |
| Workspace Tests | `cargo test --workspace --locked` | PASS | 48 test binaries: **440 passed, 0 failed, 35 ignored** (hardware/LLVM-19 gated) |
| Repository Verifier | `python3 scripts/verify.py` | PASS | Full workspace verification + all 18 `examples/**/*.mn` (EN + MN + negative) |
| Doc Examples Verifier | `python3 scripts/release/verify_docs.py target/release/mn` | PASS | 5/5 documented programs verified; 0 unverified markdown code fences |
| Security & Panic Audit | `python3 scripts/c18_security.py` | PASS | `panic_hits: []`, 5 fuzz targets verified, workflow `PASS` |
| Independence Qualification | `bash selfhost/verify_independence.sh` | PASS | 3-way fixed-point SHA-256, zero-libc ELF check, `env -i` parity, 17 negative checks, cross-targets, tools, benchmarks |

## 2. Self-Hosting & New Test Suites (`mn-core`)

| Test Target | Result | Coverage |
|---|---|---|
| `mnbc18_stdlib` | 6 passed, 0 failed | MNBC v18 opcodes/builtins (`SetAt`, `Append`, `Slice`, fs, time, `OsRandom`), O(1) COW VM path, `BootstrapBudget`, all U14 `std/*.mn` modules |
| `n05` | 6 passed, 0 failed | Confirms `import std::math` preserves exact MNBC v8 encoding (`MNBC\x08\x00`) after `std/math.mn` expansion |
| `selfhost_frontend` | 2 passed, 0 failed | Self-hosted Unicode/NFC, bilingual MN/EN lexing, parser, `mn.toml` multi-module loading, `E_SCRIPT`, `E_CONFUSABLE`, `E_TYPE`, `E_SHAPE`, `E_IMMUTABLE`, `E_MOVE`, `E_EXHAUSTIVE`, `E_DUPLICATE`, `E_MAIN`, `E_MODULE_CYCLE` |
| `selfhost_midend` | 1 passed, 0 failed | Self-hosted AST -> MIR/SSA -> Optimizer -> MNBC v18 encoder/verifier -> MNVM execution + Stage 0 VM decode parity |
| `selfhost_backend` | 1 passed, 0 failed | Self-hosted x86-64 native ELF64 codegen + zero-libc syscall runtime execution (`env -i`), COW fork capacity regression test, `ET_REL` `.o`, AArch64 ELF64, WASM32 binary emission |
| `selfhost_qualification` | 1 passed, 0 failed | End-to-end Rust integration check verifying `stage2_mn == stage3_mn` fixed point and clean-room `env -i` native compile+run |

## 3. U18 4-Stage Fixed-Point Bootstrap Results

| Stage Transition | Environment | Wall Time | Output Binary | Size (bytes) | SHA-256 |
|---|---|---|---|---|---|
| Stage 0 -> Stage 1 | `target/release/mn bootstrap selfhost/src/main.mn -- build selfhost -o target/selfhost/stage1_mn --rebuild` | 42.689s | `stage1_mn` | 1,344,488 | `bda497b6463716805dd5d55a9c3f9ca2e05ff1e0b3afd8606f37c4b23eeda53d` |
| Stage 1 -> Stage 2 | `env -i PATH=/nonexistent ./target/selfhost/stage1_mn build selfhost -o target/selfhost/stage2_mn --rebuild` | 82.417s | `stage2_mn` | 1,344,488 | `bda497b6463716805dd5d55a9c3f9ca2e05ff1e0b3afd8606f37c4b23eeda53d` |
| Stage 2 -> Stage 3 | `env -i PATH=/nonexistent ./target/selfhost/stage2_mn build selfhost -o target/selfhost/stage3_mn --rebuild` | 28.547s | `stage3_mn` | 1,344,488 | `bda497b6463716805dd5d55a9c3f9ca2e05ff1e0b3afd8606f37c4b23eeda53d` |

Binary inspection of `stage3_mn`:
- `ldd target/selfhost/stage3_mn`: `not a dynamic executable`
- `readelf -h`: `ELF64`, `EXEC (Executable file)`, `Advanced Micro Devices X86-64`
- `readelf -l`: Single `LOAD` segment + `GNU_STACK` (`RW`, non-executable stack), zero `PT_INTERP`, zero shared libraries.

## 4. Clean-Room Conformance & Negative Checks (`selfhost/verify_independence.sh`)

- **4-Way Execution Parity** (`Native ELF64` == `Self-Hosted MNVM` == `Self-Hosted MNBC on Stage 0 VM` == `Stage 0 Interpreter`): Verified identical output (`14 144`) on recursive + iterative workload under `env -i PATH=/nonexistent`.
- **Bilingual Dual-Script Conformance**: Full program mixing Mongolian (`функц`, `хувьсагч`, `хэрэв`, `буцаах`, `хэвлэх`) and English constructs with structs, enums, generics, `match`, `Vec`, `Map`, `Option`/`Result`, floats, and rank-2 tensor `matmul` compiled and executed under `env -i`.
- **Multi-Module `mn.toml` + Syscall File IO**: Verified multi-file project build, `std::fs` write/read/exists/remove under `env -i`.
- **Cross-Targets**:
  - `x86_64-linux-obj` (`--emit-obj`): Valid `ELF64` `REL` (`Advanced Micro Devices X86-64`) with `R_X86_64_PLT32` relocations.
  - `aarch64-linux` (`--target aarch64-linux`): Valid `ELF64` `EXEC` (`AArch64`, `0xb7`).
  - `wasm32` (`--target wasm32`): Valid 142-byte WebAssembly binary (`\0asm\x01\x00\x00\x00`).
- **Incremental Cache & Ecosystem Tools** (all under `env -i PATH=/nonexistent`): `build` (cache miss + `[cache hit]`), `check`, `test`, `fmt`, `doc`, `lsp --check`, `debug`, `prof`, `package`, `clean`.
- **Negative Diagnostics Verified (17/17)**:
  - 13 compile-time errors: `E_PARSE`, `E_NAME`, `E_TYPE`, `E_IMMUTABLE`, `E_MOVE`, `E_EXHAUSTIVE`, `E_SHAPE`, `E_SCRIPT`, `E_CONFUSABLE`, `E_DUPLICATE`, `E_MAIN`, `E_MODULE_CYCLE`, plus Mongolian diagnostic localization (`--lang mn` -> `Алдаа[...]`).
  - 4 runtime traps (non-zero exit + `Error[E_TRAP]` on stderr): integer division by zero, `i64` addition overflow, out-of-bounds vector indexing, explicit `Result::Err` unwrap trap.

## 5. Native Performance Benchmarks (Linux x86-64, compiled by `stage3_mn`)

| Benchmark | Workload | Output | Wall Time |
|---|---|---|---|
| `native_fib30` | Recursive `fib(30)` (~2.69M calls) | `832040` | `0.0191s` |
| `native_sum1m` | Tight loop summing `1..=1,000,000` | `500000500000` | `0.0081s` |
| `native_mm4x4_1k` | 1,000 iterations of `4x4` `Tensor<f64>[4,4]` `matmul` + reduction | `96000` | `0.0046s` |
| `s0_interp_fib12_ref` | Stage 0 interpreter baseline (`fib(12)` + loop) | `14 144` | `0.0060s` |
