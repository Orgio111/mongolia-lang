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
