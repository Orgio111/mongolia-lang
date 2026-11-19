# Phase 13 verification
Host Rust 1.100.0, Cargo on x86_64-unknown-linux-gnu, Debian GNU/Linux 13. All six mandatory commands ran. The exact command ledger and raw output are under verification/phase13/.

| Command | Exit | Result |
|---|---:|---|
| cargo build --workspace --locked | 0 | Debug binary and core library built |
| cargo build --release --workspace --locked | 0 | Optimized host artifacts built |
| cargo test --workspace --locked | 0 | 97 passed, three timing probes ignored in ordinary test mode |
| cargo fmt --all -- --check | 0 | Workspace formatting passed |
| cargo clippy --workspace --all-targets --locked -- -D warnings | 0 | Both crates and their test targets passed |
| cargo audit | 0 | Scanned the locked production graph |
| cargo audit --file fuzz/Cargo.lock | 0 | Scanned the separate fuzz workspace |
| cargo test --release --workspace --locked | 0 | 97 passed, three timing probes ignored in ordinary test mode |

The ignored probes are measurements. Stage samples and the legacy benchmark use explicit release workloads. Five ASan fuzz campaigns completed 50,000 runs each. Both packaged example projects were run, checked and tested. Single-file examples and documented source snippets were verified with the CLI. The installed host binary was tested after archive extraction, including checksum rejection and refusal to overwrite. Two independent remapped offline release builds produced identical bytes.

The compiler tests exercise cross-module generic specialization, bound failures, duplicate impls, nominal identity, match exhaustiveness, callbacks, propagation, re-exports, private types, Unicode HIR equivalence, source locations, malformed bytecode, immutable collection updates, resource failure and independent numerical references. Phase 12 evidence remains in verification/recovery. Four additional Rust targets passed compile-only checks; no hosted CI execution was observed.

The host's lscpu command exited 1 because the virtual CPU sysfs topology is absent. CPU model was recovered from /proc/cpuinfo, independently recorded in phase8-benchmark.json. cargo-audit was initially absent; the pinned tool was installed and both actual audit scans succeeded.
