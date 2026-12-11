# C01 Security Findings and Residual Risks

**Historical baseline before current remediation:** `3c8a983b567bda4c64bf8bc84446d613f638cf09`
**Assessment type:** Defensive repository and compiler baseline review
**Important:** These are evidence-based residual risks and qualification gaps. They are not all confirmed exploitable vulnerabilities, and no new VXN identifier or CVSS score is assigned by C01.

## Current remediation note

Current default workspace checks pass. OpenVINO SDK-backed execution, MLIR execution, and cargo-audit are not current PASS evidence because those external tools are unavailable in this environment. Earlier local results remain historical and are labeled accordingly below.

## 1. Findings

### Rust toolchain reproducibility skew

- **Status:** FIXED AND VERIFIED LOCALLY
- **Impact:** A build can use a different compiler than the repository's declared `rust-toolchain.toml`, weakening reproducibility and making native/backend evidence harder to compare.
- **Evidence:** `rust-toolchain.toml` requests `1.100.0`. The repository rustup override was cleared; current pinned commands report `rustc 1.100.0` and `cargo 1.100.0`.
- **Root cause:** A stale local rustup override selected `1.102.0-nightly`; the user's global Cargo config also injects nightly-only `-Zshare-generics=y` and `sccache`.
- **Remediation:** Keep the repository pin. Run stable validation with isolated HOME/Cargo config or remove the global nightly-only settings outside this repository.
- **Verification:** Pinned debug/release build, workspace tests, format, strict Clippy, OpenVINO SDK test, and cross-target checks passed. The global Cargo config remains a local environment hazard, not a repository change.

### Optional OpenVINO SDK environment dependency

- **Status:** ENVIRONMENT-BLOCKED, EXPECTED
- **Impact:** `--all-features` builds fail when the optional OpenVINO C SDK is not installed or `OPENVINO_ROOT` is absent.
- **Evidence:** `crates/mn-backend-openvino/build.rs` emits `set OPENVINO_ROOT to the OpenVINO 2025.4.0 SDK directory`.
- **Security/reliability meaning:** This is an explicit external trust/toolchain boundary, not evidence of a default-workspace vulnerability.
- **Recommended remediation:** Keep the feature optional, document required header/library checks, and provide a controlled CI job or preflight that reports the missing SDK without implying a source failure. Keep the in-process request cap and add cancellation/session/cache concurrency coverage before stronger service claims.
- **Verification:** Earlier SDK-qualified tests, Clippy, and local conformance passed with the extracted OpenVINO 2025.4.0 SDK. Current source adds cooperative cancellation, persistent in-process sessions, same-process cache-compilation serialization, bounded cache entries, and request limiting; current SDK-backed execution remains blocked. Physical GPU/NPU numerical execution and distributed service behavior remain unverified.

### Optional MLIR tool dependency

- **Status:** ENVIRONMENT-BLOCKED, EXPECTED
- **Impact:** MLIR/native commands cannot run without a verified `mlir-opt`/LLVM 19.1.7 toolchain.
- **Evidence:** `mn-cli/src/mlir.rs` checks for upstream LLVM/MLIR `19.1.7`; `MN_MLIR_TOOLS` selects the external tools.
- **Security/reliability meaning:** External tool execution is a trust boundary. An arbitrary or incompatible executable must not be treated as qualified.
- **Recommended remediation:** Use trusted package sources, verify tool versions/hashes, preserve the default build's independence from MLIR, and fail closed on mismatch.
- **Verification:** Earlier local tools reported `19.1.7`; recorded Phase 16–18 and runner differential evidence passed for the bounded Linux CPU subset. No current verified `mlir-opt` is available.

### Dependency advisory scan

- **Status:** HISTORICAL LOCAL PASS; CURRENT NOT_EXECUTED
- **Impact:** A missing advisory tool prevents current lockfile review.
- **Evidence:** `cargo-audit 0.22.1` was installed in an isolated Cargo home and ran serially against `Cargo.lock` and `fuzz/Cargo.lock`; both exited 0 with zero findings.
- **Remediation:** Keep the reviewed tool version in scheduled CI/release jobs and retain lockfile scan output as release evidence.
- **Verification:** Earlier root and fuzz lockfile scans PASS. Current `cargo-audit` is unavailable, so this remediation does not claim a current scan.

### Release signing and provenance remain absent

- **Status:** OPEN — RELEASE BLOCKER
- **Impact:** A locally built archive cannot yet be treated as an authenticated official release artifact.
- **Evidence:** Current release qualification retains `RELEASE GATE: HOLD`; no authorized signing key/signature evidence is available in this baseline.
- **Recommended remediation:** Establish key ownership, protected signing workflow, source-to-artifact provenance, checksums, and verification instructions before v1.0 publication.
- **Verification:** Local archive/checksum and provenance metadata checks pass within their stated scope; signature qualification is not complete.

### Hosted CI and cross-platform evidence unavailable

- **Status:** OPEN — QUALIFICATION GAP
- **Impact:** Local compile checks do not establish Windows/macOS/AArch64/WASM runtime behavior, hosted runner behavior, or release workflow behavior.
- **Evidence:** Pinned local `cargo check --workspace --locked` passed for `aarch64-unknown-linux-gnu`, `wasm32-wasip1`, `x86_64-pc-windows-gnu`, `x86_64-apple-darwin`, and `aarch64-apple-darwin`. Hosted CI and target runtime execution remain not executed.
- **Recommended remediation:** Run the pinned, least-privilege workflows on authorized hosted runners and record actual results. Do not convert configured jobs or cross-target checks into runtime PASS evidence.
- **Verification:** Local cross-target compile checks and workflow/static checks pass; hosted execution remains not executed.

### Internal invariant assertions can panic

- **Status:** FIXED AND VERIFIED LOCALLY
- **Impact:** A violated internal transformation invariant could terminate the process rather than return a diagnostic.
- **Evidence:** The two reported `panic!` sites were replaced with an AST assertion in the parser test and `Result<_, Error>` diagnostics in project source/test helper paths. `grep -R "panic!(" crates --include='*.rs'` returns no matches.
- **Remediation:** Preserve Result-based diagnostics for source/project paths; keep ordinary invalid input covered by regression and stress tests.
- **Verification:** Pinned debug/release workspace tests and strict Clippy pass; no crate `panic!` occurrences remain. This does not claim that all `.unwrap()`/`.expect()` in test-only or invariant code are audited.

### Unicode confusable policy is intentionally limited

- **Status:** PARTIAL
- **Impact:** Selected Latin/Cyrillic skeleton collisions and mixed-script checks reduce risk but do not provide full UTS39 coverage for every confusable or script policy case.
- **Evidence:** `SPEC.md` explicitly states that the policy is conservative and not a full Unicode UTS39 implementation.
- **Recommended remediation:** Version a reviewed confusable table/script policy and add adversarial regression cases before making stronger language-security claims.
- **Verification:** Current lexer tests and fuzz evidence cover the implemented subset only.

### Resource limits are not a process sandbox

- **Status:** DOCUMENTED LIMITATION
- **Impact:** Parser/runtime fuel, depth, output, and tensor allocation limits do not cap all host process memory, CPU, file, or operating-system resources.
- **Evidence:** `SPEC.md` and `KNOWN_LIMITATIONS.md` describe bounded execution but explicitly exclude a total process-memory/security sandbox guarantee.
- **Recommended remediation:** Treat untrusted execution as requiring process/capability isolation and OS-level resource controls. Keep language-level limits as defense in depth.
- **Verification:** Bounded runtime/resource tests pass; whole-process isolation was not claimed or tested.

### Package registry and install security are not implemented

- **Status:** NOT IMPLEMENTED
- **Impact:** Dependency confusion, archive traversal, registry provenance, package signatures, and install-script policy cannot be considered solved for a non-existent general registry.
- **Evidence:** Current source supports local project/module behavior, while package resolver/registry/publishing are deferred.
- **Recommended remediation:** Design source identity, lockfile checksums, signatures, permissions, archive extraction limits, and no-script-by-default behavior before enabling external packages.
- **Verification:** No package registry qualification was attempted.

### Status documentation is inconsistent across historical snapshots

- **Status:** DOCUMENTATION INTEGRITY RISK
- **Impact:** A maintainer or release operator may mistake a historical “planned” or “unavailable” statement for current source status, or vice versa.
- **Evidence:** `STATUS.md`, `IMPLEMENTATION_STATUS.md`, `EXPANSION_V3_MATRIX.md`, `V1_RELEASE_READINESS.md`, `KNOWN_LIMITATIONS.md`, and `UNIFIED_ARCHITECTURE.md` contain dated or stale claims relative to HEAD.
- **Recommended remediation:** Keep historical reports immutable but designate one current status index and link dated evidence from it. `C01_REPOSITORY_AUDIT.md` and `COMPILER_FEATURE_REGISTRY.json` provide the C01 baseline.
- **Verification:** Discrepancies were recorded; historical documents were not rewritten in C01.

## 2. Security-positive evidence

The following defensive controls were observed or inherited from the current verified baseline:

- Result-based diagnostics and bounded UTF-8 spans in the source path.
- Checked tensor dimension/allocation arithmetic in the implemented subset.
- Bounded runtime depth, fuel, output, and tensor work policies.
- Bytecode versioning, verification, bounds checks, and differential tests for the supported subset.
- LSP framing/request bounds and process regressions from prior remediation.
- Pinned GitHub Actions references, read-only workflow permissions, and disabled checkout credential persistence in local workflow checks.
- Root/fuzz `cargo-audit 0.22.1` scans pass with zero findings.
- Miri, ASan stress, and bounded fuzz campaign evidence recorded by prior security work.
- SBOM identity/archive digest agreement for the current local release evidence.

These controls do not close the open findings above or change the release gate.

## 3. Security conclusion

No new critical exploitable vulnerability was dynamically confirmed by C01. The principal security decision is a qualification decision: the project is suitable for continued bounded compiler development, but not for an authenticated v1.0 release or untrusted general-purpose execution claim.

```text
RELEASE GATE: HOLD
```
