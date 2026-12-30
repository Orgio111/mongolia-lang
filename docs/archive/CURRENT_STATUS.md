# Mongolia-lang current status

**Status date:** 2026-12-13
**Repository:** `Orgio111/mongolia-lang`
**Branch:** `main`
**C16 verification baseline:** `a057fb12205699fb16c5745101802997bd813e6f`
**C17-C20 verification:** `scripts/c17_toolchain.py`, `scripts/c18_security.py`, `scripts/c19_benchmark.py`, `scripts/c20_release_gate.py` (2026-12-13)
**Workspace version:** `0.4.0-dev.3`
**Release gate:** `HOLD`

This is the canonical current-status index. Earlier phase, V1, and audit reports are historical evidence for the snapshot named in each report; they do not override this document or the actual source tree. The exact commit used for any later release decision must be captured with `git rev-parse HEAD` at verification time.

## Implemented and locally verified

The bounded C02-C20 compiler/runtime/toolchain scope is implemented in the repository and has local Linux x86-64 evidence. C16 adds an offline exact-version package graph, deterministic `mn.lock` verification, private package build/test staging, and bounded compiler subprocesses; it does not claim a public/network registry. C15 adds compile-only checks for installed foreign targets and host Linux archive qualification; it does not claim foreign runtime support. C13 re-executes the existing physical CUDA worker contract on the local RTX 4050 and records WebGPU as blocked when its external Python dependency is absent. C11 adds focused qualification of the existing static rank-2 tensor contract across reference, MNVM, and MNBC paths; C12 qualifies the existing first-order pure AD subset across reference, MNVM, and MNBC paths. The supported scope includes the bilingual frontend, bounded control flow, bounded nominal/generic data, reference runtime, MNBC/MNVM paths, C05 explicit immutable move for local/parameter strings and rank-2 tensors, C06 standard-library surface, first-order AD subset, LSP framing, and optional bounded MLIR/native/OpenVINO integrations. C07 qualifies the existing Linux x86-64 native AOT subset; C08 hardens its private paired C ABI with independent C11/C++20 consumers; C09 hardens host-side OpenVINO admission, deadline, cancellation, and native timeout handling; C10 qualifies strict bounded CPU optimization, runtime dispatch, and the fixed four-column kernel. These phases do not claim general ownership/borrowing, a general native compiler, source-level concurrency, public FFI, or authenticated package distribution. C17 adds bounded developer tooling: multi-document LSP with hover/references/rename/signatureHelp/semanticTokens, `mn fmt`, `mn repl`, and debugger locals inspection (`v`). C18 records the unsafe inventory, production panic scan (zero hits), and resource-limit evidence; bounded fuzz runs remain NOT_EXECUTED where `cargo-fuzz` is absent. C19 adds local Linux x86-64 benchmark evidence (debug profile, timed subprocesses). C20 keeps the release gate at HOLD for `0.4.0-dev.3`; v1.0.0 is not claimed.

The following checks passed in an isolated Cargo environment using the declared Rust 1.100.0 toolchain:

- `cargo metadata --locked`
- `cargo check --workspace --locked`
- `cargo build --workspace --locked`
- `cargo build --workspace --release --locked`
- `cargo test --workspace --locked`
- `cargo test --workspace --release --locked`
- `cargo fmt --all -- --check`
- `cargo clippy --workspace --all-targets --locked -- -D warnings`
- `MN_TEST_COMPILER="$PWD/target/debug/mn" python3 -m unittest -v scripts/test_mn_package.py` (11 passed)
- `cargo test --locked -p mn-core --test c11 -- --nocapture` (8 passed)
- `cargo test --locked -p mn-core --test c12 -- --nocapture` (6 passed)
- `cargo build --locked -p mn-cli`
- `cargo build --locked --release -p mn-cli`
- `python3 scripts/verify.py`
- `python3 scripts/verify_install.py`
- `python3 scripts/security/check_workflows.py`
- `python3 scripts/release/check_sbom.py`
- `python3 -m compileall -q scripts tools`
- `git diff --check`

Additional bounded local evidence recorded in the linked reports:

- `cargo-audit 0.22.1` scanned `Cargo.lock` and `fuzz/Cargo.lock`; both reported zero findings.
- OpenVINO 2025.4.0 SDK-backed C09 tests passed: 13 tests covering bounded admission, one deadline budget, cancellation-aware waits, session identity, native timeout budget handling, device alias resolution, and unavailable-device rejection. A separate external-fixture live run passed CPU inference, cache/session reuse, eight concurrent requests, bad-cache recovery, and cooperative cancellation; Python static/dynamic/INT8 conformance passed against ONNX references.
- LLVM/MLIR 19.1.7 bounded Linux x86-64 qualification passed for the documented subset; C07/C08 phase16/17 suites pass with native tool override, CFG diagnostic, stdout-failure, and private C ABI consumer coverage.
- `C10 CPU evidence passed: 23 MLIR modules, 27 native cases at O0-O3, 3,322 sanitizer kernel cases per dispatch lane, and two current strict 4x4 benchmark gates. See `C10_BUILD_VERIFICATION.md` and `verification/c10/`.
- `C11` tensor evidence passed: 8 focused tests cover bilingual rank-2 `f64` arithmetic, rectangular matmul, transpose/sum, static diagnostics, limits, dynamic/N-D rejection, C05 move compatibility, and reference/MNVM/MNBC parity. See `C11_BUILD_VERIFICATION.md` and `verification/c11/`.
- `C12` AD evidence passed: 6 focused tests cover scalar/tensor `grad`, `jvp`, `vjp`, bilingual aliases, repeated/disconnected graph edges, rejection limits, and reference/MNVM/MNBC parity. Independent numerical checks covered 24 scalar and 6 tensor coordinates; benchmark artifact resolution and 12 workloads passed. See `C12_BUILD_VERIFICATION.md` and `verification/c12/`.
- C13 physical NVIDIA CUDA evidence passed for the documented RTX 4050 f64 worker workloads, including bilingual/rectangular parity, malformed protocol, failure diagnostics, cleanup, and `compute-sanitizer`; this is not general GPU qualification. OpenVINO Add inference also passed, bounded, on `GPU.0` Intel UHD iGPU, `GPU.1` NVIDIA RTX 4050 dGPU, and generic `GPU` alias resolution.
- C14 hybrid evidence passed: 13 interpreter/optimized-MNVM/unoptimized-MNVM/MNBC cases, plus scalar/tensor native AOT parity; existing MLIR/native suites passed.
- C15 host archive evidence passed: two independent Linux x86-64 GNU release builds were byte-identical; archive checksum, installer, bilingual examples, negative diagnostics, and CLI exit checks passed. Locked compile-only checks passed for AArch64 Linux GNU, WASI, and Apple x86-64/AArch64.
- C16 package evidence passed: 11 resolver/integration tests, fresh local registry graph lock/verify/build/bytecode verify/exec/test, deterministic source staging, lock tamper rejection, path/cycle/identity/collision rejection, and symlink/source-entry rejection. See `C16_BUILD_VERIFICATION.md` and `verification/c16/C16_PACKAGE_CONFORMANCE.json`.
- Miri, ASan stress, bounded fuzzing, LSP protocol, and SBOM identity checks have recorded local evidence.

## Explicit qualification boundaries

These states are intentional and must not be reported as PASS:

| Area | Current state | Meaning |
|---|---|---|
| Bounded CPU optimization | `PASS, bounded` | C10 strict O0-O3, runtime-dispatch, forced-baseline, sanitizer and two current 4x4 benchmark gates pass on one Linux x86-64 host. See `C10_BUILD_VERIFICATION.md`. |
| Hosted GitHub Actions runtime | `NOT_EXECUTED` | Workflow source/static policy checks pass locally; hosted runner/billing execution was not run. |
| Windows/macOS/AArch64/WASM runtime | `NOT_EXECUTED` | C15 compile-only checks exist for AArch64 Linux GNU, WASI, and Apple targets; musl/MSVC targets are unavailable locally. No foreign runtime/archive qualification was run. |
| Physical Intel GPU | `PASS, bounded` | OpenVINO Add inference executed on enumerated `GPU.0` Intel UHD iGPU; this does not qualify all models, device loss, or production load. |
| Physical Intel NPU | `NOT QUALIFIED` | No NPU hardware/plugin execution was available. |
| OpenVINO distributed service | `NOT IMPLEMENTED / NOT APPLICABLE` | The repository has no distributed service/worker protocol to qualify. |
| Artifact signing and hosted provenance | `NOT EXECUTED` | No authorized signing key or hosted attestation was supplied. Verification-only tooling is present. |
| Explicit immutable move | `PASS, bounded` | C05-R2 supports local/parameter `string` and rank-2 tensor transfer with `E_MOVE` checks and MNBC v6 opcode 37; general ownership remains unsupported. |
| General ownership/borrowing and public package registry | `NOT_IMPLEMENTED` | Borrowing, lifetimes, references/views, mutation, collection moves, network registry, publishing, signatures, yanking, and authenticated provenance remain roadmap gaps. C16 only accepts a bounded offline package graph. |
| JIT/hybrid execution | `DEFERRED_BY_DESIGN` | C14 qualified interpreter/MNVM/MNBC parity and bounded native AOT parity; no executable JIT is claimed. See `C14_BUILD_VERIFICATION.md` and `JIT_ARCHITECTURE.md`. |
| C11 tensor scope | `PASS, bounded` | Static positive rank-2 CPU `f64` tensor behavior and backend parity passed; dynamic/N-D/view/device features remain outside scope. See `C11_ACCEPTANCE_DECISION.md`. |
| C13 physical CUDA | `PASS, bounded` | RTX 4050 worker parity, protocol rejection, failure diagnostics, cleanup, partial-block operations, and `compute-sanitizer` passed. WebGPU rerun is blocked by missing Python `wgpu`; see `C13_BUILD_VERIFICATION.md`. |

C15 adds `TARGET_SUPPORT_MATRIX.md`, `C15_BUILD_VERIFICATION.md`, and `verification/c15/C15_PLATFORM_CONFORMANCE.json`. C16 adds `C16_BUILD_VERIFICATION.md` and `verification/c16/C16_PACKAGE_CONFORMANCE.json`. The host package is qualified only on Linux x86-64; foreign compile checks are not runtime evidence. The package driver is offline and exact-version only.

The OpenVINO SDK and MLIR tools are external prerequisites, not repository binaries. The current C09 local paths are explicit and bounded; they do not replace live workload, hardware, hosted, or release qualification:

```text
OPENVINO_ROOT=/tmp/mn-openvino-2025.4.0/openvino
MN_MLIR_TOOLS=/home/arajim/mn-toolchains/LLVM-19.1.7-Linux-X64/bin
```

Their preflight availability does not replace workload, hardware, hosted, or release qualification.

## C13 device qualification caveat

The C13 CUDA result is limited to the strict-f64 worker and recorded Linux RTX 4050 workloads. The WebGPU worker could not be rerun because the current Python environment has no `wgpu` module. No general GPU, NPU, f32, device residency, stream overlap, device-loss, or hardware performance claim is made.

## Known documentation/source caveat

One remaining `panic!` occurrence is in a test-only impossible branch at `crates/mn-core/src/frontend/project.rs:662`. It is not on the production user-input path. Current documentation must describe this accurately; no claim is made that every test-only assertion or `unwrap`/`expect` has been removed.

The user-global Cargo configuration injects nightly-only flags and a wrapper, so reproducible local validation uses isolated `HOME`, `CARGO_HOME`, target directory, and wrapper variables. This is an environment hazard outside the repository, not a source failure.

## Release decision

The local bounded development baseline is healthy within the stated Linux scope, but the project is not an authenticated v1.0 release candidate. Keep:

```text
RELEASE GATE: HOLD
```

Open release blockers are hosted CI evidence, cross-platform runtime qualification, Intel NPU qualification, authorized artifact signing/provenance, broad backend qualification, and the intentionally unsupported compiler/ecosystem scope documented in `COMPILER_FEATURE_REGISTRY.json` and `KNOWN_LIMITATIONS.md`.

See `C10_BUILD_VERIFICATION.md`, `C10_ACCEPTANCE_DECISION.md`, `C10_EXECUTION_PLAN.md`, `C09_BUILD_VERIFICATION.md`, `C09_ACCEPTANCE_DECISION.md`, `C08_BUILD_VERIFICATION.md`, `C08_INTEROPERABILITY_REPORT.md`, `C07_BUILD_VERIFICATION.md`, `C07_NATIVE_COMPILER_REPORT.md`, `RELEASE_QUALIFICATION.md`, `SECURITY_TEST_MATRIX.md`, `FINDINGS_REGISTER.json`, and `COMPILER_COMPLETION_MATRIX.md` for the detailed matrices.
