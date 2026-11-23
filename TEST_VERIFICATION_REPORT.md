# Phase 14 local verification

Linux x86-64, Rust 1.100.0. The pinned Phase 13 baseline passed 97 tests. Phase 14 passed 113 Rust tests in each of debug and release. Three timing probes per profile are ignored by the ordinary suites. The phase benchmark runs separately.

| Command | Exit | Evidence |
|---|---:|---|
| `cargo build --workspace --locked` | 0 | [log](verification/phase14/check-00.log) |
| `cargo build --release --workspace --locked` | 0 | [log](verification/phase14/check-01.log) |
| `cargo test --workspace --locked` | 0 | [log](verification/phase14/check-02.log) |
| `cargo test --release --workspace --locked` | 0 | [log](verification/phase14/check-03.log) |
| `cargo fmt --all -- --check` | 0 | [log](verification/phase14/check-04.log) |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | 0 | [log](verification/phase14/check-05.log) |
| `python scripts/phase14_gradients.py target/release/mn` | 0 | [log](verification/phase14/check-06.log) |
| `python scripts/verify.py` | 0 | [log](verification/phase14/check-07.log) |
| `python scripts/release/verify_docs.py target/release/mn` | 0 | [log](verification/phase14/check-08.log) |
| `python scripts/phase13_project_conformance.py target/release/mn` | 0 | [log](verification/phase14/check-09.log) |
| `python scripts/phase12_diff.py target/release/mn` | 0 | [log](verification/phase14/check-10.log) |
| `python scripts/phase13_wire_compat.py ../recovery-target/release/mn target/release/mn` | 0 | [log](verification/phase14/check-11.log) |
| `python scripts/release/inventory.py` | 0 | [log](verification/phase14/check-12.log) |

The differential corpus verified 108 source-mode comparisons and 88 standalone images. The separate legacy-wire suite passed 88 cross-version executions. Both cargo-audit scans returned exit 0. See verification/phase14/audit.log. The numerical report records the independent error measurements and tolerances.

All five libFuzzer targets ran with AddressSanitizer, 50,000 iterations each. Use cargo +nightly-2026-11-12 fuzz run TARGET fuzz/corpus/TARGET fuzz/seeds/TARGET -- -runs=50000 -seed=14003 -max_len=4096 -timeout=10 with ASAN_OPTIONS=detect_leaks=0. See verification/phase14/fuzz.log. The initial leak-enabled lexer campaign completed the iterations but exited 1 because the host prevents LeakSanitizer process inspection. Leak detection remains unverified on this host. Native Windows, native macOS, and hosted CI were not executed for this commit.
