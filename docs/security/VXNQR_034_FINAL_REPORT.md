# VXNQR-MN-034 Final Qualification Technical Archive

- **Date (UTC):** 2026-12-30
- **Repository:** `Orgio111/mongolia-lang`
- **Branch:** `fix/vxnqr-034-remediation`
- **Starting HEAD:** `9940601e0b41382da69cf5d1d8db50656abc75e5` (Merge PR #9, 9 commits ahead of prompt baseline `c9f3419b975d896c55a70b8d2382cc91188d46c6`)
- **Milestone Commits:**
  - `d0dfcc3` — `security(phase1): isolate self-hosted runners, harden workflow scanner, fix CI root causes (VXN-100, VXN-106)`
  - `dc3b7bc` — `security(phase2): isolate agent runtime, enforce checkpoint/SSRF/AI resource budgets (VXN-089, VXN-093, VXN-098, VXN-102, VXN-103)`
  - `ce231c0` — `security(phase3): harden FFI, C runtime, host capabilities, MNBC auth, cancellation (VXN-071..073, VXN-075, VXN-091, VXN-092, VXN-107)`
  - `845e35f` — `security(phase4): harden Unicode/lexer/parser, type/shape, IR verifiers, runtime parity (VXN-074, VXN-097, VXN-105)`
  - `1a6c88d` — `feat(phase5): harden CPU SIMD, GPU RAII lifecycle, and real WebGPU/WGSL kernel backend (VXN-076)`
  - `80bc1ac` — `security(phase6): sync SBOM, add CVE/deny/secret scans, signed provenance (VXN-104)`
  - `89481f9` — `test(phase7): add 6 fuzz targets, unified security regression suites, and CI qualification gates`
  - `4c030b8` — `feat(phase8): verify reproducible Stage 1-3 self-hosting, clean-room build, and compiler parity`
  - Phase 9 evidence commit — records this archive, `docs/security/VXNQR_034_PROGRESS.md`, refreshed scan reports, and Mongolian `MORNING_REPORT.md`.

## 1. Host Environment Summary
- **CPU:** Intel(R) Xeon(R) Platinum 8581C (4 vCPUs; `avx2`, `fma`, `avx_vnni`, `avx512f`, `avx512_bf16`, `avx512_vnni`)
- **RAM / Disk:** 15 GiB RAM, 85 GiB free disk
- **Rust:** `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `LLVM version: 23.1.5`
- **C Compiler / Sanitizers:** `gcc 13.3.0` (`-fsanitize=address,undefined` functional); `clang 18.1.3` (missing `libclang_rt.asan`)
- **Python:** Python 3.12 (`cryptography 50.0.2`, `pytest 9.2.0`)
- **Missing External Hardware / Tooling:** NVIDIA RTX 4050 GPU (`nvidia-smi`/`nvcc`), nightly Rust/`miri`/`cargo-fuzz`, `cargo-audit`, `cargo-deny`, `pip-audit`, `gitleaks`, `trufflehog`, `minisign`, `cosign`, LLVM 19 / `mlir-opt-19`, Python `torch`/`numpy`/`bs4`/`yaml`/`nacl`/`requests`.

## 2. Final Verification Matrix (20/20 `EXIT=0`)

| Gate | Command Summary | Exit | Measured Output |
|---|---|---|---|
| `fmt` | `cargo fmt --all -- --check` | `0` | Clean formatting across entire workspace |
| `clippy` | `CARGO_BUILD_JOBS=3 cargo clippy --workspace --all-targets --locked -- -D warnings` | `0` | Zero warnings |
| `cargo_test_workspace` | `CARGO_BUILD_JOBS=3 cargo test --workspace --no-fail-fast --locked` | `0` | 72 test suites, **520 passed, 0 failed, 35 ignored** |
| `cargo_test_rust_core` | `CARGO_BUILD_JOBS=3 cargo test --manifest-path rust_core/Cargo.toml --no-fail-fast --locked` | `0` | 5 test suites, **18 passed, 0 failed** (9 unit + 8 FFI safety + 1 FFI 500-mut fuzz smoke) |
| `cargo_check_fuzz` | `CARGO_BUILD_JOBS=3 cargo check --manifest-path fuzz/Cargo.toml` | `0` | All 11 libFuzzer targets compile offline |
| `c_runtime_asan_ubsan` | `gcc -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined ...` | `0` | **5/5 PASS** (`fd_cleanup`, `max_file_size`, `truncated_file`, `allocation_overflow`, `open_failure_cleanup`) |
| `check_workflows` | `python3 scripts/security/check_workflows.py` | `0` | 6 workflows audited, 0 errors, only `self-hosted-qualification.yml` carries 2 owner-guarded self-hosted jobs |
| `ci_security` | `python3 -m unittest discover -s tests/ci_security -v` | `0` | **8/8 OK** (0.008s) |
| `check_sbom` | `python3 scripts/release/check_sbom.py` | `0` | `SBOM.spdx.json` (28) & `SBOM-complete.spdx.json` (52) valid |
| `scan_secrets_history` | `python3 scripts/security/scan_secrets.py --git-history --report docs/security/SECRET_SCAN_REPORT.md --fail-on-findings` | `0` | **1,298 files, 93 commits, 0 findings** |
| `audit_dependencies` | `python3 scripts/security/audit_dependencies.py` | `0` | 51 crate entries inventoried across 3 lockfiles (`cargo-audit`/`cargo-deny`/`pip-audit` honestly `NOT EXECUTED`) |
| `ai_security` | `python3 -m unittest discover -s tests/ai_security -v` | `0` | **13/13 OK** (2.269s) |
| `checkpoint` | `python3 -m unittest discover -s tests/checkpoint -v` | `0` | **8/8 OK** (0.266s) |
| `supply_chain` | `python3 -m unittest discover -s tests/supply_chain -v` | `0` | **6/6 OK** (0.013s) |
| `cross_platform` | `python3 -m unittest discover -s tests/cross_platform -v` | `0` | **6/6 OK** (0.001s) |
| `bootstrap` | `python3 -m unittest discover -s tests/bootstrap -v` | `0` | **3/3 OK** (0.031s) |
| `pytest_mn_dsl` | `pytest -v tests/test_mn_dsl.py` | `0` | **8/8 passed** (0.03s) |
| `verify_independence` | `bash selfhost/verify_independence.sh` | `0` | Zero-libc ELF64, `env -i`, 5-way parity, WASM32, AArch64, 13+4 negative checks |
| `verify_reproducible` | `python3 scripts/verify_reproducible.py` | `0` | `"equal": true` (see digests below) |
| `qualification_20_domains` | `python3 scripts/security/run_qualification_suite.py --include-bootstrap` | `0` | **20 PASS, 0 FAIL, 0 NOT_EXECUTED / 20 domains** |

## 3. Reproducible Build & Self-Hosting Cryptographic Digests

### Stage 1 / Stage 2 / Stage 3 Self-Hosted Compiler Fixed Point (`H01`)
- `stage1_mn` (1,424,568 bytes): `69853a3aa08e40f4d796e0d454b9acfa7258f47e5a5f376651114e777f4eab55`
- `stage2_mn` (1,424,568 bytes): `69853a3aa08e40f4d796e0d454b9acfa7258f47e5a5f376651114e777f4eab55`
- `stage3_mn` (1,424,568 bytes): `69853a3aa08e40f4d796e0d454b9acfa7258f47e5a5f376651114e777f4eab55`
- `sha256(stage1_mn) == sha256(stage2_mn) == sha256(stage3_mn)` (**BIT-FOR-BIT 3-WAY FIXED POINT**).

### Dual-Tree Release Build (`scripts/verify_reproducible.py`)
- `mn` (5,188,152 bytes): `2c75f3b5bcacce4f0467175241be870752332719998431bb28daffdaaad8bd17` (`equal: true`)
- `mn-train` (3,300,296 bytes): `e45e1e48e4c11fb434b8e81d9739ff84c3ab848a8e2e28ecc952a9063f17c4d1` (`equal: true`)

### `selfhost/verify_independence.sh` Microbenchmarks
- `native_fib30`: `0.0065s` (`out=832040`)
- `native_sum1m`: `0.0040s` (`out=500000500000`)
- `native_mm4x4_1k`: `0.0020s` (`out=96000`)
- `s0_interp_fib12_ref`: `0.0026s` (`out=14 144`)

## 4. Notable Real Bugs Discovered & Fixed During Audit
1. **CI Self-Hosted Exposure (`VXN-100` / `VXN-106`):** `rust.yml` and `ci.yml` exposed `[self-hosted, Linux, X64]` to public `pull_request` events, and `check_workflows.py` returned a false PASS.
2. **C Runtime `FILE*` Leak (`VXN-071`):** `mn_write_file` short-circuited `(put == len) && (fclose(f) == 0)`, leaking `FILE*` on short writes; fixed and verified under GCC 13 ASan/UBSan.
3. **FFI Caller Buffer Mismatch Caught by `ffi_fuzz_smoke.rs`:** Our new 500-mutation PRNG fuzz smoke harness triggered a real glibc `double free or corruption (out)` (`SIGABRT`) when the caller passed raw `u16` count instead of `slot_cap * SLOT_SIZE` and `(k * n).div_ceil(4)` instead of row-padded `n * k.div_ceil(4)`. Fixed in both `fuzz/fuzz_targets/ffi.rs` and `rust_core/tests/ffi_fuzz_smoke.rs`, enforcing strict round-trip assertions.
4. **Duplicate `Drop` & Anonymous `Op::Bind`:** Removed duplicate `impl Drop for ResidentSession` in `resident.rs` and handled legacy anonymous `Op::Bind`/`Op::TryBind` alongside strict `verify_cfg_dominance` in `machine/mod.rs`.

## 5. Open External Blockers & Release Gate Verdict
- **Verdict: `HOLD` (NOT `Security Qualified` / NOT `v1.0 release-ready`).**
- All locally executable code fixes, unit/integration/security tests, sanitizers (GCC ASan/UBSan), reproducible builds, and 3-way self-hosting fixed point succeeded (`20/20 EXIT=0`).
- Honest remaining external gates (tracked in `docs/security/VXNQR_034_ISSUES.md`):
  1. `CI-BILLING-LOCK` — Remote Ubuntu/Windows/macOS GitHub Actions runners cannot start until billing lock is cleared.
  2. `HOST-NO-GPU` — Live physical NVIDIA RTX 4050 CUDA / WebGPU execution was not executed on this CPU-only sandbox.
  3. `HOST-NO-MIRI-NIGHTLY` — Nightly `miri` UB verification and live `cargo-fuzz`/libFuzzer campaigns were not executed.
  4. `HOST-NO-SECURITY-BINARIES` — Online `cargo-audit`, `cargo-deny`, `pip-audit`, `gitleaks`, `trufflehog`, `minisign`, `cosign` scans were not executed.
  5. `HOST-NO-TORCH` / `HOST-NO-LLVM19` — Live PyTorch GPU tensor load and LLVM 19 / `mlir-opt-19` conformance were not executed.
  6. Production Ed25519 release signing key and hosted attestation remain pending authorized CI execution (`VXN-017`).
