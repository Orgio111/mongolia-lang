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
