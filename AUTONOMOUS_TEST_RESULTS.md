# AUTONOMOUS TEST RESULTS

## Baseline (HEAD `4e4d2f7`)

| Check | Command | Result | Notes |
|---|---|---|---|
| Clippy | `cargo clippy --locked --workspace --all-targets -- -D warnings` | PASS | 0 warnings (12.33s) |
| Format | `cargo fmt --all -- --check` | PASS | Clean |
| Doc examples | `python3 scripts/release/verify_docs.py target/debug/mn` | PASS | 5/5 inline documented programs |
| Workspace tests | `cargo test --workspace --locked` | PASS | Exit 0 (`mn-train`: 99 passed, 0 failed, 5 CUDA tests ignored; `mn-core` doc-tests: 1 passed; earlier crates truncated by `tail -n 80`, full totals captured in final sweep) |

(Updated after each phase.)
