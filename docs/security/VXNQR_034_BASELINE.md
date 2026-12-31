# VXNQR-MN-034 Baseline Audit (`fix/vxnqr-034-remediation`)

- **Date (UTC):** 2026-12-30
- **Repository:** `Orgio111/mongolia-lang`
- **Current HEAD:** `9940601e0b41382da69cf5d1d8db50656abc75e5` (Merge pull request #9 from `Orgio111/feat/mn-audit-fixes-v1`)
- **Reference Baseline Commit:** `c9f3419b975d896c55a70b8d2382cc91188d46c6`
- **Commits since `c9f3419` (9 commits):**
  - `9940601` Merge pull request #9 from `Orgio111/feat/mn-audit-fixes-v1`
  - `56393fe` chore(phase7): v1.0 verification, reproducible build check, post-fix scorecard, MORNING_REPORT.md
  - `1061b36` feat(phase6): unified mn CLI, mn pkg, multi-file LSP, JSON-RPC DAP, Ed25519 signing
  - `152f2fd` feat(phase5): unified mn ai engine — Transformer, LoRA/QLoRA, BitNet 1.58b, KV cache, distillation, DDP
  - `f891123` feat(phase4): GPU capability contract, MNG3 persistent pool, full WGSL/CUDA emitters
  - `534fa0f` feat(phase3): CPU SIMD kernels, deterministic MLIR/LLVM lowering, AOT/JIT parity
  - `48dc169` feat(phase2): selfhost universal syntax parity with 3-way fixed point and cross-OS PAL
  - `594b086` feat(phase1): real End::Spawn concurrency, real kernel codegen, fast VM, N-D TIR and multi-param AD
  - `a406968` fix(phase0): sync SBOM, fix REPL defs, repair MNMF checksum, organize root docs

## 1. Host Hardware & Toolchain Audit
- **CPU:** Intel(R) Xeon(R) Platinum 8581C CPU @ 2.10GHz (4 vCPUs; flags include `avx2`, `fma`, `avx_vnni`, `avx512f`, `avx512_bf16`, `avx512_vnni`)
- **RAM:** 15 GiB total, ~15 GiB available, 8.0 GiB swap
- **Disk:** 98G total, 85G available (`overlay`)
- **GPU:** None (`nvidia-smi` missing, `nvcc` missing)
- **Build cap:** `CARGO_BUILD_JOBS=3`
- **Installed tools:** `rustc 1.100.0`, `cargo 1.100.0`, `rustup 1.29.3` (`clippy`, `rustfmt`), `gcc 13.3.0` (**`-fsanitize=address,undefined` WORKS**), `g++ 13.3.0`, `clang 18.1.3` (no `libclang_rt.asan`), `python3 3.12.16` (`cryptography 50.0.2`, `urllib3 2.8.0`), `pytest 9.2.0` (pipx venv without project PYTHONPATH), `gh 2.103.3` (authenticated as `Orgio111`), `sha256sum 9.4`, `openssl`, `node`, `readelf`, `ldd`
- **Missing tools (host limit):** `cargo-audit`, `cargo-deny`, `cargo-fuzz`, nightly Rust, `miri`, `pip-audit`, `gitleaks`, `trufflehog`, `minisign`, `cosign`, LLVM 19 / `mlir-opt-19`, Python `torch`/`numpy`/`bs4`/`yaml`/`nacl`/`requests`

## 2. GitHub Actions CI Failure Reconciliation
- **CI Run `#49` (`52304587238` — `Rust conformance`, `schedule` on `main`):**
  - `test (ubuntu-latest)`: failed in 8s — *"The job was not started because your account is locked due to a billing issue."*
  - `test (windows-latest)`: failed in 2s — *"The job was not started because your account is locked due to a billing issue."*
  - `test (macos-latest)`: failed in 10m3s — *"The job was not started because your account is locked due to a billing issue."*
  - `fuzz-and-advisories`: timed out after 24h waiting for `self-hosted` runner.
  - `mlir-conformance`: timed out after 24h waiting for `self-hosted` runner.
  - `test (self-hosted, Linux, X64)`: timed out after 24h waiting for `self-hosted` runner.
- **PR #9 Runs (`52782788114`, `52782787950`):**
  - `benchmark`, `dependencies`, `qualify` all blocked by the same GitHub account billing lock.
- **Note:** `rust.yml`, `ci.yml`, `distribution.yml`, `nexus-qualification.yml` exist; `rust.yml` and `ci.yml` expose `[self-hosted, Linux, X64]` to public `pull_request` events (`VXN-100`), and `scripts/security/check_workflows.py` falsely reported `PASS` (`VXN-106`).

## 3. Baseline Local Test Results
- `cargo test --workspace --no-fail-fast --locked`: `EXIT=0` (all crates pass; `mn-train` 108 passed, 5 ignored; `mn-verify` 3 passed; doc-tests pass).
- `cargo test --manifest-path rust_core/Cargo.toml --no-fail-fast`: `EXIT=0` (9 passed, 0 failed).
- `cargo check --manifest-path fuzz/Cargo.toml`: `EXIT=0` (5 existing targets compile).
- `cargo fmt --all -- --check`: `FAIL` (formatting diffs in `mn-cache`, `mn-cli`, `mn-train`).
- `cargo clippy --workspace --all-targets --locked`: `14 warnings` (`mn-train`: 10, `mn-cache`: 3 dup/warnings, `mn-cli`: 1) -> would FAIL `-D warnings`.
- `python3 scripts/security/check_workflows.py`: `EXIT=0` (**FALSE PASS** — failed to catch `self-hosted` on `pull_request` and matrix `self-hosted`).
- `python3 scripts/release/check_sbom.py`: `EXIT=0` (`28` packages including `mn-cache`, `mn-ffi`, `mn-verify`).
- `pytest -v tests/`: `ERROR` collecting `tests/test_mn_dsl.py` (`ModuleNotFoundError: mn_dsl` without `PYTHONPATH=.`) and `6 skipped`.
- `bash selfhost/verify_independence.sh`: `EXIT=1` (`MISSING executable: target/selfhost/stage1_mn` — not built yet in fresh clone).

## 4. Initial Reconciliation of `VXN-071` – `VXN-107`
| ID | Area / Component | Baseline Evidence | Baseline State |
|---|---|---|---|
| VXN-071 | `bootstrap/runtime/mn_runtime.c:61-69` | `mn_write_file` uses `(put == len) && (fclose(f) == 0)` — short-circuits and leaks `FILE*` on short write! | OPEN |
| VXN-072 | `bootstrap/runtime/mn_runtime.c:24-59` | `mn_read_file` has no max file size cap, no `fstat`/regular-file check, no `EINTR`/partial read loop, unchecked `len + 1` | OPEN |
| VXN-073 | `crates/mn-core/src/engine/host.rs:39-82` | Thread-local global `ROOT` without scoped RAII capability tokens, expiry, revocation, or per-op permissions | OPEN |
| VXN-074 | Rust VM vs Native parity | Needs shared conformance parity corpus covering overflow, div-zero, UTF-8, move, shapes, I/O, cancellation | OPEN |
| VXN-075 | `crates/mn-core/src/model_format.rs:119,264`, `codec.rs` | CRC-32 only; lacks cryptographic SHA-256 + HMAC-SHA256/Ed25519 envelope, replay/epoch/nonce, bounded decode | OPEN |
| VXN-076 | `crates/mn-core/src/engine/gpu_contract.rs`, `resident.rs`, `machine/cuda.rs` | `Mng3SlabPool` lacks RAII `ScopedDeviceBuffer`, `device_id` scoping, stream/event lifecycle, `ResidentSession::Drop` | OPEN |
| VXN-089 | `omni_peb/train_eval.py:366` | `weights_only=True` present in source, lacks preflight/regression test proving enforcement & CPU-first load | NEEDS TEST & HARDEN |
| VXN-091 | `crates/mn-core/src/engine/{values,runtime,machine/execute}.rs` | Only instruction `Fuel` exists; lacks cooperative `CancelToken` / `Instant` deadline & thread cancellation | OPEN |
| VXN-092 | `rust_core/src/{ffi,ternary,delta_tile}.rs` | Some `checked_mul` present; lacks `u16` dim cap in `delta_tile`, `NaN`/negative `eps`, non-finite `gamma`, alignment & alias checks | PARTIAL |
| VXN-093 | `omni_peb/agent_runtime.py:281-377` | Basic SSRF guard exists; lacks relative-redirect `urljoin`, redirect cap, integer IPv4 handling, trailing dot strip, audit redaction | PARTIAL |
| VXN-097 | Compiler/runtime semantic parity | Covered with `VXN-074`/`VXN-105` in shared parity corpus | OPEN |
| VXN-098 | `omni_peb/train_eval.py:364-370` | Loads straight to `dev` (`cuda`), no `NaN`/`Inf` check, no dtype/config/shape/VRAM preflight | OPEN |
| VXN-100 | `.github/workflows/{rust,ci}.yml` | `[self-hosted, Linux, X64]` directly exposed on `pull_request` events! | CRITICAL/HIGH OPEN |
| VXN-102 | `omni_peb/agent_runtime.py:173-278` | No `start_new_session=True`, no `os.killpg` reaping (orphan grandchild leak), piped fallback lacks timeout pg kill, no `setrlimit`/output cap | HIGH OPEN |
| VXN-103 | `omni_peb/train_eval.py:364-370` | No pre-allocation checkpoint inspection, zip bomb check, pickle gadget static scan, or RTX 4050 5GB VRAM budget | HIGH OPEN |
| VXN-104 | `release/SBOM.spdx.json`, `scripts/release/check_sbom.py` | Workspace crates now present (28 pkgs), but lacks SPDX schema validation & multi-lockfile complete SBOM (`rust_core`, `fuzz`, Python, C) | PARTIAL |
| VXN-105 | Rust vs native/selfhost parity | Needs unified parity matrix test suite | OPEN |
| VXN-106 | `scripts/security/check_workflows.py` | Misses `self-hosted` on `pull_request`, matrix runners, reusable workflows, write perms on untrusted triggers, `secrets: inherit`, unsafe `${{ github.event.* }}` | HIGH OPEN |
| VXN-107 | `rust_core/src/ffi.rs` | Missing alignment checks, aliasing checks, `out_cap` validation for query mode & matmul, and mandatory 8-test suite | HIGH OPEN |
