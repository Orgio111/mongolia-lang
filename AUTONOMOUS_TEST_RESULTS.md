# AUTONOMOUS TEST RESULTS

## Baseline (HEAD `4e4d2f7`)

| Check | Command | Result | Notes |
|---|---|---|---|
| Clippy | `cargo clippy --locked --workspace --all-targets -- -D warnings` | PASS | 0 warnings (12.33s) |
| Format | `cargo fmt --all -- --check` | PASS | Clean |
| Doc examples | `python3 scripts/release/verify_docs.py target/debug/mn` | PASS | 5/5 inline documented programs |
| Workspace tests | `cargo test --workspace --locked` | PASS | Exit 0 (`mn-train`: 99 passed, 0 failed, 5 CUDA tests ignored; `mn-core` doc-tests: 1 passed; earlier crates truncated by `tail -n 80`, full totals captured in final sweep) |
| MNBC 18 & stdlib | `cargo test -p mn-core --test mnbc18_stdlib --locked` | PASS | 6/6 passed (0.31s), clippy 0 warnings, fmt clean |
| Selfhost frontend (U01–U06) | `cargo test -p mn-core --test selfhost_frontend --locked` | PASS | 2/2 passed (10.53s debug): bilingual MN, NFC, `E_SCRIPT`, `E_CONFUSABLE`, `E_SHAPE`, `E_IMMUTABLE`, `E_MOVE`, `E_EXHAUSTIVE`, `E_DUPLICATE`, sibling-block shadowing, `sema.mn` project parse (2 modules), `E_MAIN`, `E_MODULE_CYCLE` |

(Updated after each phase.)
