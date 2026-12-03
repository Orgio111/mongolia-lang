<<<<<<< Updated upstream
=======
<<<<<<< HEAD
## Phase 25 qualification

See V1_CONFORMANCE_REPORT.md and verification/phase25/linux.json for the Phase 25 replay and its two failed gates.

## Phase 24 development

Python 3.12.14, NumPy 2.3.5, Linux x86-64. In experimental/inference, MN_TEST_COMPILER pointing to the existing Linux mn 0.4.0-dev.2 binary, python3 -m unittest -v test_decoder exited 0 (7 tests). python3 benchmark.py exited 0. The matrix projection ran in both syntax variants on both execution backends. Cargo debug/release builds, tests, fmt, clippy, cargo audit and Rust fuzz workflows were NOT EXECUTED: no Cargo on this host.

# Phase 18 verification

The verification bundle contains commands.json, the full phase-end SHA, environment, exit status and log for each exact-commit check. Run the locked workspace debug/release builds and tests, cargo fmt --all -- --check, and both default/all-feature Clippy with warnings denied. The development run counted 126 default tests in each build profile and 130 all-feature tests; the explicit real-tool CFG test runs separately. The regression suite preserves examples, Phase 11–15 behavior, MLIR verification, standalone installation and independent-build equality.

The Phase 18 suite runs 27 programs at four strict native optimization levels and compares stdout, stderr and exit status with MNVM. It separately tests the fused rounding witness at all four levels and the Phase 17 publication, cleanup and ELF invariants. The ABI test covers 3,322 shape/input combinations per build across O0–O3, normal dispatch and forced baseline, under AddressSanitizer and UndefinedBehaviorSanitizer. Registry checksum/license checks, production and fuzz-lock RustSec audits, and five 50,000-run seeded fuzz campaigns form the other local checks. Hosted CI and additional hardware remain external gates. See BENCHMARK_SUITE.md and verification/phase18 for the independent performance gate.

# Phase 17 local verification

The compared baseline is Phase 16 commit 87863d4e12b87282a639360b7e984b95994d70ac. The clean end-commit verification archive includes commands.json with checkout SHA, command lines, exit codes and individual logs. The primary build host, Rust compiler, system linker and LLVM tools are recorded in verification/phase17/toolchain.txt.

| Suite | Local engineering observations |
| --- | --- |
| Locked workspace | Debug and release builds and test suites, format check and Clippy with warnings denied. 126 default tests in each profile; 130 all-feature debug tests. Feature Clippy also ran. |
| Earlier phase behavior | Full examples, install and documentation checks, 116 source differential pairs, 96 images, 88 cross-version executions, 168 legacy CLI comparisons, Phase 13 projects, Phase 14 gradients and Phase 15 training/replay. |
| MLIR and native | Real 19.1.7 toolchain, 23 Phase 16 modules and explicit CFG test. 52 native differential cases. Linked executable tested without tools in PATH. Link failure and destination collision tests included. |
| Reproducibility | Independent trees produced identical feature-enabled compiler and trainer bytes and verified MLIR. The native suite compared executable bytes in two output directories. |
| Dependency checks | Cargo audit with the production and fuzz locks and the cached-checksum/license inventory. |
| Safety | Six types of behavior are checked: byte-span mapping, resource admission, output rollback, trap recovery across generated frames, absence of overwrites and ordinary cleanup. The five fuzz targets ran 50,000 iterations each with seed 20261118. ASan/UBSan was exercised for the bridge. LeakSanitizer thread inspection was unavailable on this host. |
| External gates | Hosted CI and native execution on additional OS/architecture pairs were not executed. |

The conformance script is scripts/phase17_native.py. The benchmarking command and statistical method are in PERFORMANCE_COMPARISON.md. Historical Phase 16 verification follows.

# Phase 16 local verification

Linux x86-64, Rust 1.100.0, MLIR 19.1.7. The implementation run passed 126 default debug and 126 default release Rust tests. The all-features debug suite passed 128 tests. Three timing probes are opt-in. The real explicit-CFG runner test ran separately with the pinned tools and host adapter.

| Command | Exit | Evidence |
| --- | ---: | --- |
| `cargo build --workspace --locked` | 0 | [check-00.log](verification/phase16/check-00.log) |
| `cargo build --release --workspace --locked` | 0 | [check-01.log](verification/phase16/check-01.log) |
| `cargo test --workspace --locked` | 0 | [check-02.log](verification/phase16/check-02.log) |
| `cargo test --release --workspace --locked` | 0 | [check-03.log](verification/phase16/check-03.log) |
| `cargo fmt --all -- --check` | 0 | [check-04.log](verification/phase16/check-04.log) |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | 0 | [check-05.log](verification/phase16/check-05.log) |
| `cargo test --workspace --all-features --locked` | 0 | [check-06.log](verification/phase16/check-06.log) |
| `cargo clippy --workspace --all-targets --all-features --locked -- -D warnings` | 0 | [check-07.log](verification/phase16/check-07.log) |
| `python3 scripts/verify.py` | 0 | [check-08.log](verification/phase16/check-08.log) |
| `python3 scripts/release/verify_docs.py target/release/mn` | 0 | [check-09.log](verification/phase16/check-09.log) |
| `python3 scripts/phase12_diff.py target/release/mn` | 0 | [check-10.log](verification/phase16/check-10.log) |
| `python3 scripts/phase13_project_conformance.py target/release/mn` | 0 | [check-11.log](verification/phase16/check-11.log) |
| `python3 scripts/phase14_gradients.py target/release/mn` | 0 | [check-12.log](verification/phase16/check-12.log) |
| `python3 scripts/phase15_training.py target/release/mn-train` | 0 | [check-13.log](verification/phase16/check-13.log) |
| `python3 scripts/phase13_wire_compat.py ../recovery-target/release/mn target/release/mn` | 0 | [check-14.log](verification/phase16/check-14.log) |
| `python3 scripts/phase11_compat.py ../phase15-final-check/target/release/mn target/release/mn` | 0 | [check-15.log](verification/phase16/check-15.log) |
| `cargo audit --file Cargo.lock` | 0 | [check-16.log](verification/phase16/check-16.log) |
| `cargo audit --file fuzz/Cargo.lock` | 0 | [check-17.log](verification/phase16/check-17.log) |
| `python3 scripts/release/inventory.py` | 0 | [check-18.log](verification/phase16/check-18.log) |
| `python3 scripts/verify_reproducible.py` | 0 | [check-19.log](verification/phase16/check-19.log) |
| `cargo build --locked --release -p mn-cli --features mlir --target-dir /workspace/scratch/b590b31c351d/p16-feature-target` | 0 | [check-20.log](verification/phase16/check-20.log) |
| `python3 scripts/phase16_mlir.py /workspace/scratch/b590b31c351d/p16-feature-target/release/mn /tmp/mn16-tools/usr/lib/llvm-19/bin` | 0 | [check-21.log](verification/phase16/check-21.log) |

The wire suite passed 88 cross-version executions, the legacy CLI corpus passed 168 comparisons, and the backend differential corpus passed 116 source-mode comparisons and 96 compiled images. Phase 15 replay and Phase 14 gradient acceptance passed. The two independent default release builds produced identical hashes for mn and mn-train. Both RustSec scans finished successfully and the inventory verified 14 dependency hashes and license entries.

The five ASan fuzz targets each completed 50,000 iterations using nightly-2026-11-12, cargo-fuzz 0.13.2, seed 16003, max_len 4096, timeout 10 seconds and detect_leaks=0. Run from the repository root with `cargo +nightly-2026-11-12 fuzz run TARGET EMPTY_CORPUS fuzz/seeds/TARGET -- -runs=50000 -seed=16003 -max_len=4096 -timeout=10`. The project target also exercises lowering. See verification/phase16/fuzz.log. Verification of external IR execution is in MLIR_CORRECTNESS_REPORT.md and verification/phase16/cfg-runner.log. Hosted CI, native Windows and macOS MLIR execution, and leak detection were not executed here.

Two separate offline feature builds also produced equal hashes for mn, mn-train and the emitted matmul.mlir. Reproduce with `python3 scripts/verify_reproducible.py --mlir` and the pinned verifier on PATH or in MN_MLIR_OPT. See verification/phase16/feature-reproducible.log.

## Phase 20 development checkpoint

Linux x86-64, Rust 1.100.0: cargo build --workspace --locked, cargo build --release --workspace --locked, cargo test --workspace --locked (126 tests), cargo fmt --all -- --check, and cargo clippy --workspace --all-targets --locked -- -D warnings all exited 0. tools/cuda/check_host.sh also exited 0. Hardware tests, cargo-fuzz and cargo-audit: NOT EXECUTED in this run.

## Phase 21

On Linux x86-64 with Rust 1.100.0, cargo build --workspace --locked,
cargo build --release --workspace --locked, cargo test --workspace --locked
(126 tests), cargo fmt --all -- --check and cargo clippy --workspace --all-targets
--locked -- -D warnings exited 0. tools/webgpu/conformance.py and
tools/cuda/check_host.sh exited 0 with the release CLI. Physical GPU, browser,
device loss, fuzzing and dependency audit: NOT EXECUTED for this checkpoint.

## Phase 22

Locked debug and release workspace builds, 128 tests, format and all-target Clippy passed on Linux. See LSP_CONFORMANCE_REPORT.md.
=======
>>>>>>> Stashed changes
# Phase 11 local verification

Environment: Linux x86_64, Rust 1.100.0. Exact invocations, exit codes and transcripts are in verification/phase11/commands.json and cmd-00.log through cmd-13.log. The Phase 10 baseline rebuilt locally and passed its existing test suite before the new checks. The final local development build passed these gates:

| Command | Exit | Result |
|---|---:|---|
| cargo build --workspace --locked | 0 | Debug build |
| cargo build --release --workspace --locked | 0 | Release build |
| cargo test --workspace --locked | 0 | 72 passed; two timing probes ignored |
| cargo fmt --all -- --check | 0 | Format check |
| cargo clippy --workspace --all-targets --locked -- -D warnings | 0 | Warnings denied |
| cargo test --release --workspace --locked | 0 | 72 passed; two timing probes ignored |

A preliminary Clippy check identified a method implementation below a test module. Moving it above the module resolved the warning. The negative log is retained alongside the final run.

- Seven added tests cover deterministic resolved calls and local slots, source-order inference, isolation, invalid returns, static and dynamic equality obligations, explicit conversion boundaries, malformed syntax, localized errors, an exact HIR snapshot and original decomposed-identifier byte spans. The corruption test injects eleven invalid HIR states. Generated differential tests compare equivalent English and Mongolian modules and their numerical output for 33 input values.
- The accepted foundation corpus, two new cast examples, clean installed CLI and exact numerical oracle passed. See cmd-07.log, cmd-08.log and cmd-09.log. See COMPATIBILITY_REPORT.md for the additional parent/child differential.
- Three ASan fuzz campaigns completed 50,000 runs each (seed 20261119, maximum 4096 bytes, timeout 10 seconds, detect_leaks=0). Summaries are in verification/phase11/fuzz-*.log. Leak checking remains open.
- The locked dependency inventories were verified. Two isolated offline release builds produced identical native executables (cmd-13.log). These results apply to the recorded toolchain and host. Hosted platform CI and an independent maintainer review are separate gates.
<<<<<<< Updated upstream
=======
>>>>>>> 5eef5308bfb3846067873443bfd2537afb9974fe
>>>>>>> Stashed changes
