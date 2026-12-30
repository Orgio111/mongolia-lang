# Platform support

## C15 current contract

Linux x86-64 GNU is the only target with current local package and runtime evidence. C15 added locked compile-only checks for installed AArch64 Linux, WASI, and Apple targets. Compile-only evidence must not be read as archive or runtime qualification. See [`TARGET_SUPPORT_MATRIX.md`](TARGET_SUPPORT_MATRIX.md), [`C15_BUILD_VERIFICATION.md`](C15_BUILD_VERIFICATION.md), and [`verification/c15/C15_PLATFORM_CONFORMANCE.json`](verification/c15/C15_PLATFORM_CONFORMANCE.json).

| Release target | Local build | Package | Runtime | Hosted workflow |
|---|---|---|---|---|
| Linux x86-64 GNU | PASS | PASS, two byte-identical builds | PASS on local Linux x86-64 | NOT EXECUTED |
| Linux x86-64 musl | BLOCKED, target not installed | BLOCKED | NOT EXECUTED | NOT EXECUTED |
| Linux AArch64 GNU | PASS, compile-only | NOT EXECUTED | NOT EXECUTED | NOT EXECUTED |
| Linux AArch64 musl | BLOCKED, target not installed | BLOCKED | NOT EXECUTED | NOT EXECUTED |
| Windows x86-64 MSVC | BLOCKED, target not installed | BLOCKED | NOT EXECUTED | NOT EXECUTED |
| macOS x86-64 | PASS, compile-only | BLOCKED, Apple linker/sysroot unavailable | NOT EXECUTED | NOT EXECUTED |
| macOS AArch64 | PASS, compile-only | BLOCKED, Apple linker/sysroot unavailable | NOT EXECUTED | NOT EXECUTED |
| WASI `wasm32-wasip1` | PASS, compile-only | NOT EXECUTED | NOT EXECUTED | NOT EXECUTED |

The distribution workflow still defines hosted matrix jobs for musl, Windows MSVC, and both macOS targets. Local workflow inspection passes, but no hosted run was executed in C15. Historical claims from earlier phases are not current C15 evidence.
