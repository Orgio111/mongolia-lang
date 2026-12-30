# Target support matrix

**Current phase:** C15
**Verification date:** 2026-12-13
**Toolchain:** Rust `1.100.0`
**Release gate:** `HOLD`

Status means actual evidence, not intended workflow coverage:

- `PASS_HOST_RUNTIME`: local host archive and runtime checks passed.
- `PASS_COMPILE_ONLY`: locked cross-target compilation passed; runtime is not qualified.
- `BLOCKED`: a required local toolchain/linker/sysroot is unavailable.
- `NOT_EXECUTED`: target runtime, hosted runner, or signing evidence was not run.

| Target | Local target | Compile | Archive | Runtime | Current boundary |
|---|---:|---|---|---|---|
| Linux x86-64 GNU | yes | `PASS_COMPILE_ONLY` | `PASS` | `PASS_HOST_RUNTIME` | Only host with package and runtime evidence |
| Linux AArch64 GNU | yes | `PASS_COMPILE_ONLY` | `NOT_EXECUTED` | `NOT_EXECUTED` | No AArch64 linker/runtime/emulator evidence |
| Linux x86-64 musl | no | `BLOCKED` | `BLOCKED` | `NOT_EXECUTED` | Rust target std not installed locally |
| Linux AArch64 musl | no | `BLOCKED` | `BLOCKED` | `NOT_EXECUTED` | Rust target std not installed locally |
| Windows x86-64 MSVC | no | `BLOCKED` | `BLOCKED` | `NOT_EXECUTED` | Distribution target differs from installed Windows GNU target |
| macOS x86-64 | yes | `PASS_COMPILE_ONLY` | `BLOCKED` | `NOT_EXECUTED` | Apple linker and macOS SDK unavailable on Linux |
| macOS AArch64 | yes | `PASS_COMPILE_ONLY` | `BLOCKED` | `NOT_EXECUTED` | Apple linker and macOS SDK unavailable on Linux |
| WASI `wasm32-wasip1` | yes | `PASS_COMPILE_ONLY` | `NOT_EXECUTED` | `NOT_EXECUTED` | No WASI runtime/host capability evidence |

## Hosted distribution matrix

`.github/workflows/distribution.yml` defines hosted jobs for:

- `x86_64-unknown-linux-musl` on Ubuntu x64;
- `aarch64-unknown-linux-musl` on Ubuntu ARM;
- `x86_64-pc-windows-msvc` on Windows;
- `x86_64-apple-darwin` on Intel macOS;
- `aarch64-apple-darwin` on macOS ARM.

Workflow source inspection and local policy checks pass. No hosted job execution is evidence for this C15 run, so all hosted runtime/archive statuses remain `NOT_EXECUTED` here.

## Qualification rule

`cargo check --target` proves type/compile compatibility only. It does not prove linkability, archive correctness, execution, installer behavior, platform ABI compatibility, or performance. See [`C15_BUILD_VERIFICATION.md`](C15_BUILD_VERIFICATION.md) and [`verification/c15/C15_PLATFORM_CONFORMANCE.json`](verification/c15/C15_PLATFORM_CONFORMANCE.json).
