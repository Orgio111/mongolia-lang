# Phase 12 recovery verification

Pinned Rust 1.100.0, Linux x86_64. verification/recovery/commands.json gives arguments, exit codes and log files. Verification used the genuine Phase 11 release CLI as the previous version. The full suite was freshly executed.

| Check | Result |
|---|---|
| Locked debug and release builds | Both exit 0 |
| Locked debug and release Cargo tests | 82 passed per profile; two timing probes ignored |
| cargo fmt --all -- --check | Exit 0 |
| cargo clippy --workspace --all-targets --locked -- -D warnings | Exit 0 |
| Input and artifact comparisons | 168 Phase 11 pairs, 96 VM pairs and 76 standalone files |
| Exact matrix oracle | 192 debug and release VM invocations |
| Toolchain boundary | Installed CLI examples, inline documented examples and locked dependency inventory verified |
| Reproducibility | Two separate remapped offline release builds matched byte for byte |
| Fuzz | Four ASan campaigns, 50,000 inputs per target, seed 20261119, 4 KiB maximum, detect_leaks=0 |

The previous results remain historical. This branch carries its own source tree and evidence.
