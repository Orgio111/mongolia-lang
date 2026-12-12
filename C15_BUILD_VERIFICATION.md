# C15 Build Verification - Cross-platform compiler

**Verification date:** 2026-12-13 UTC
**Repository:** `Orgio111/mongolia-lang`
**Branch:** `security-remediation-20261209`
**Source baseline:** `c639fabe7067bd96e84c54a855d35aa5438d895b`
**Toolchain:** Rust `1.100.0`, Cargo `1.100.0`
**Host:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Environment

Local Cargo validation used:

```text
HOME=/home/arajim
CARGO_HOME=/tmp/mn-cargo
RUSTFLAGS=
RUSTC_WRAPPER=
```

The host archive build used `TMPDIR` and isolated target directories under `.tmp-c15/` because `/tmp` reached its tmpfs capacity during the first attempt. `.tmp-c15/` is temporary evidence tooling output and is not part of the source change.

## Commands and results

| Command/check | Result | Boundary |
|---|---|---|
| `cargo metadata --locked` | `PASS` | Locked five-package workspace metadata resolved |
| `cargo check --workspace --locked --target x86_64-unknown-linux-gnu` | `PASS_COMPILE_ONLY` | Host compile check |
| `cargo check --workspace --locked --target aarch64-unknown-linux-gnu` | `PASS_COMPILE_ONLY` | No AArch64 runtime or linker qualification |
| `cargo check --workspace --locked --target wasm32-wasip1` | `PASS_COMPILE_ONLY` | No WASI runtime qualification |
| `cargo check --workspace --locked --target x86_64-apple-darwin` | `PASS_COMPILE_ONLY` | No macOS linker/sysroot/runtime qualification |
| `cargo check --workspace --locked --target aarch64-apple-darwin` | `PASS_COMPILE_ONLY` | No macOS linker/sysroot/runtime qualification |
| `cargo check --workspace --locked --target x86_64-unknown-linux-musl` | `BLOCKED` | Target standard library not installed |
| `cargo check --workspace --locked --target aarch64-unknown-linux-musl` | `BLOCKED` | Target standard library not installed |
| `cargo check --workspace --locked --target x86_64-pc-windows-msvc` | `BLOCKED` | Target standard library not installed; local Windows GNU target is different |
| `cargo build --workspace --locked` | `PASS` | Debug workspace build completed with `CARGO_BUILD_JOBS=1` |
| `cargo build --workspace --release --locked` | `PASS` | Release workspace build completed with `CARGO_BUILD_JOBS=1` |
| `cargo test --workspace --locked` | `PASS` | Debug workspace tests and doc tests completed without failures |
| `cargo test --workspace --release --locked` | `PASS` | Release workspace tests and doc tests completed without failures |
| `cargo fmt --all -- --check` | `PASS` | No formatting changes required |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | `PASS` | No warnings |
| `python3 scripts/verify.py` | `PASS` | Existing `.mn` examples and install verification passed |
| `python3 scripts/release/build_binary.py x86_64-unknown-linux-gnu .tmp-c15/dist` | `PASS` | Two independent release builds produced identical bytes |
| `python3 scripts/release/verify_binary.py .tmp-c15/dist/mn-0.4.0-dev.3-x86_64-unknown-linux-gnu.zip` | `PASS` | Checksums, installer, examples, and CLI error statuses passed |
| `python3 scripts/security/check_workflows.py` | `PASS` | Three workflows, SHA-pinned actions, permissions, and checkout credential policy passed |
| `cargo audit --no-fetch` | `PASS` | Root lockfile: zero reported vulnerabilities |
| `cargo audit --no-fetch --file fuzz/Cargo.lock` | `PASS` | Fuzz lockfile: zero reported vulnerabilities |
| `python3 -m compileall -q scripts tools` | `PASS` | Python scripts compile |
| `git diff --check` | `PASS` | No whitespace errors |
| `python3 scripts/release/verify_provenance.py <host archive> --source-root .` | `HOLD` | Checksums/build metadata verified, but no signature or hosted attestation exists |

## Host archive evidence

The host archive was built twice from independent temporary source copies with locked offline dependencies. The builds produced identical binary bytes. `verify_binary.py` then passed:

- archive inventory and SHA256 checks;
- build manifest identity;
- wrong-digest installer rejection;
- correct-digest installation;
- refusal to overwrite an existing executable;
- `--version` and `--help`;
- project initialization and `.mn` checks;
- English and Mongolian examples;
- negative shape diagnostics and expected exit statuses.

Archive SHA256:

```text
0bb7a9b8af479e8e7d163e4adb975b9ebaac3a7ddb36cbbb8a2084226a55faec
```

## Foreign target attempts

Apple release archive attempts reached linking but were blocked by the Linux host environment. `x86_64-apple-darwin` lacked an Apple linker/sysroot and rejected `-arch`/`-mmacosx-version-min`; `aarch64-apple-darwin` additionally reported that `xcrun` could not find `MacOSX.sdk`. This is an environment blocker, not a source compile failure.

Linux musl and Windows MSVC targets are not installed in the local Rust toolchain. The distribution workflow installs and runs those targets on hosted runners, but no hosted run was executed during C15.

## Not claimed

- Windows, macOS, AArch64, or WASI runtime support.
- Hosted GitHub Actions runtime evidence.
- Physical device or cross-platform performance qualification.
- Artifact signing or hosted SLSA/provenance evidence.
- v1.0 release readiness.

Machine-readable record: [`verification/c15/C15_PLATFORM_CONFORMANCE.json`](verification/c15/C15_PLATFORM_CONFORMANCE.json).
