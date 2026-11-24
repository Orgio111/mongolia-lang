# Phase 15 local verification

On Linux x86-64 with Rust 1.100.0, the development workspace passed 126 Rust tests in each of debug and release. Each profile ignored three timing probes. The training benchmark ran separately. The command records below describe the implementation run. Phase 14's report is available at its phase-end commit.

| Command | Exit | Log |
| --- | ---: | --- |
| `cargo build --workspace --locked` | 0 | [check-00.log](verification/phase15/check-00.log) |
| `cargo build --release --workspace --locked` | 0 | [check-01.log](verification/phase15/check-01.log) |
| `cargo test --workspace --locked` | 0 | [check-02.log](verification/phase15/check-02.log) |
| `cargo test --release --workspace --locked` | 0 | [check-03.log](verification/phase15/check-03.log) |
| `cargo fmt --all -- --check` | 0 | [check-04.log](verification/phase15/check-04.log) |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | 0 | [check-05.log](verification/phase15/check-05.log) |
| `python scripts/phase15_training.py target/release/mn-train` | 0 | [check-06.log](verification/phase15/check-06.log) |
| `python scripts/phase14_gradients.py target/release/mn` | 0 | [check-07.log](verification/phase15/check-07.log) |
| `python scripts/verify.py` | 0 | [check-08.log](verification/phase15/check-08.log) |
| `python scripts/release/verify_docs.py target/release/mn` | 0 | [check-09.log](verification/phase15/check-09.log) |
| `python scripts/phase13_project_conformance.py target/release/mn` | 0 | [check-10.log](verification/phase15/check-10.log) |
| `python scripts/phase12_diff.py target/release/mn` | 0 | [check-11.log](verification/phase15/check-11.log) |
| `python scripts/phase13_wire_compat.py ../recovery-target/release/mn target/release/mn` | 0 | [check-12.log](verification/phase15/check-12.log) |
| `python scripts/phase11_compat.py ../p14/target/release/mn target/release/mn` | 0 | [check-13.log](verification/phase15/check-13.log) |
| `python scripts/verify_reproducible.py` | 0 | [check-14.log](verification/phase15/check-14.log) |

The CPU acceptance runner checked all seven parameters for six updates with three optimizers on two backends. It compared loss, independent derivatives and evaluation on a separate dataset, and compared uninterrupted and resumed checkpoint bytes. The five compiler fuzz targets each completed 50,000 iterations. Trainer input boundaries have dedicated malformed CSV, truncation, semantic corruption and state validation tests. Separate audit logs record dependency scans of the workspace and fuzz lockfiles. Local evidence covers the Linux host. Hosted CI and native Windows/macOS runs remain unverified.
