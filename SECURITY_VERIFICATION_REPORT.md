# Phase 13 security verification
The workspace forbids unsafe Rust in its compiler and CLI. No production Cargo dependency was added. cargo-audit 0.22.1 scanned both locks against advisory-db commit 7133866a6b44d6d3e1994ae6a48a296553c3c3da (1,550 advisories at scan time), exit 0 for each. The separate inventory checked 14 registry hashes/license entries, generated a production SPDX inventory with six packages and verified 11 notice files.

| Boundary | Mechanism and evidence |
|---|---|
| Module reads | Imports are parsed identifier paths. The loader rejects symlinks in imported components and non-regular imported source files, checks cycles/visibility and caps depth at 32, files at 64 and combined UTF-8 source near 1 MiB. The Unix symlink rejection and source-origin diagnostics have regression tests. Use a trusted project directory that is stable during compilation. |
| Type checking | Nominal IDs and payloads, array bounds, callback signatures and trait coherence are checked before execution. One scalar parameter gives at most four alternatives per declaration. Retained specialized functions are capped at 8,192 for a linked project. The verified subset excludes recursively stored nominal values. |
| Runtime data | Collection length is capped at 4,096. Indexing returns Option. Updates preserve the original value. Allocation products, tensor allocation and numerical work budgets remain checked. Buffered output is discarded on a failing run. |
| Bytecode | Unknown tags, underflow, invalid layout/arity/handler and wrong-format instructions are rejected. Imported bytecode is verified before exec and disasm. MNBC 2 supports only the documented extensions. |
| Dynamic testing | ASan lexer, parser, runtime, bytecode and project targets each completed 50,000 runs with seed 20261119, maximum input length 4096, timeout 10 seconds and detect_leaks=0. Logs and exits are in verification/phase13/fuzz-*. |
| Distribution | Two independent offline builds matched, the packaged binary's SHA-256 and input inventory were checked, and installer negative cases passed. Signing and hosted attestations remain release work. |

The file checks use ordinary filesystem operations and have a race if a separate writer replaces path components during the read. A single whole-process heap quota, an adversarial filesystem sandbox and leak detection were outside this verification. Locally constructed ASTs and Rust callbacks are trusted API inputs. The current Unicode confusable policy and draft Mongolian catalog retain the limitations documented in the foundation.
