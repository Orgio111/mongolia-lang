# Phase 12 reconstruction from conversation history

The verified GitHub parent is 466302e4f058bca55abc6851274918bbe49342a5 (tree 8b7ef4f5f5c5011f00c796c1cd9fb62fd80c3ae3). Commit, tree and blob objects were restored through authenticated, read-only GitHub access and checked by Git object hash. The parent test suite passed before editing. The original local-only 98614559177216d574c79fddff7aeba5b158b154 archive and exact working tree were unavailable. This is a newly built local recovery branch. Reports and test output under verification/recovery come from this run.

## Recovered behavior

The implementation lowers Phase 11 typed HIR to reusable typed MIR temporary windows. MIR validation precedes optional same-span literal-load fusion. The compiler emits MNBC 1; the decoder validates a complete image before execution. Both keyword sets use the same checked AST backend and MNVM. Source execution still defaults to AST. The engine shares range checks, scalar conversions, float/tensor kernels and buffered output between backends. The VM implements call frames, typed locals, expression metering, branch instructions, stack traces, allocation/dispatch limits and trace hooks.

## Fresh local gates

All five requested Cargo build, test, format and lint commands exited 0. Debug and release each passed 82 tests with two timing probes ignored. 168 parent/candidate comparisons agreed, 96 raw/optimized/ref source comparisons agreed, 76 saved images executed and 192 independent numerical/negative matrix CLI checks passed. Four ASan campaigns ended after 50,000 inputs each. Two remapped offline release builds produced identical binaries. See TEST_VERIFICATION_REPORT.md, PERFORMANCE_COMPARISON.md and verification/recovery for the exact commands and results.

The recovered protocol and language behavior have direct fixtures. Historical archive identity, hosted platform CI, leakage under LeakSanitizer and release certification are unverified. No GitHub ref, tag or release was changed.
