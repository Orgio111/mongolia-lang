<<<<<<< Updated upstream
=======
<<<<<<< HEAD
# Phase 13 compatibility

| Surface | Status |
|---|---|
| v0.1.x user programs, English/Mongolian/mixed syntax | 168 exact legacy CLI comparisons passed against the recovered parent. Existing arithmetic, casts, fused operation ordering, shape checks and default interpreter behavior are retained. |
| Phase 12 artifacts | MNBC 1 reader and writer compatibility exercised in both directions. New instructions/types select MNBC 2. Phase 12 correctly rejects format 2. See DIFFERENTIAL_TEST_REPORT.md. |
| Compiler source dependencies | Same two Rust workspace crates and same locked external production versions. mn-core exposes new development AST variants; exhaustive Rust matches in external clients may require updates. |
| Linux x86-64 GNU | Debug/release build, tests, runtime and binary installation verified locally. |
| Linux AArch64 GNU, Windows x86-64 MSVC, macOS x86-64 and AArch64 | cargo check --locked --workspace --all-targets --target TARGET returned 0 for all four. Linking, installation and execution on these targets were not performed. |
| Hosted multi-platform Actions | Configured; NOT EXECUTED on this local development branch. |
| Future ABI, source interchange and GPUs | No cross-image nominal linking, stable FFI, AD or device ABI in this build. |

The stable v0.1.x Git refs were outside this change. Compatibility testing covers the recorded corpus. Diagnostic location formatting and early resolver error order for new syntax are development interfaces.
=======
>>>>>>> Stashed changes
# Compatibility with v0.1.2

The parent source ZIP inventory passed verification. Its Git tree was 21dc90ea8b008ead24e6fd8c5027cbdc9b7fa147, identical to the Phase 10 tree imported on GitHub at 5332080fbffdbe0b9c6a5a168a0a46a9356e4cf7. The local reconstruction has independent commit metadata. The GitHub development branch descends from the actual main commit.

scripts/phase11_compat.py ran both release CLIs on the same paths: all 11 old example files, 11 additional valid/error/malformed fixtures, and 20 generated bilingual tensor programs. For each input it compared check and run in English and Mongolian. All 168 comparisons agreed byte-for-byte on stdout and stderr, including the numeric exit status. See verification/phase11/compatibility.json. The independent dyadic matrix oracle passed 192 debug/release CLI invocations. Newly valid explicit cast programs are intentionally outside the old grammar.

The checked Rust API retains check, validate and run and adds hir_dump(). The public AST enum gains a Cast variant; Rust clients exhaustively matching ExprKind need a new arm. Programmatically constructed AST spans must be ordered within their function for HIR verification. The numeric runtime rules for older source are preserved. Neither the internal HIR representation nor its text format is a stable serialization ABI.
<<<<<<< Updated upstream
=======
>>>>>>> 5eef5308bfb3846067873443bfd2537afb9974fe
>>>>>>> Stashed changes
