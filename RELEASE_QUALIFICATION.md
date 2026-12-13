# Release qualification

Candidate version: `0.4.0-dev.3`

Current source is a development release. This document records local evidence for the `0.4.0-dev.3` bounded Linux x86-64 scope and does not promote it to `v1.0.0`. The canonical status index is [`CURRENT_STATUS.md`](CURRENT_STATUS.md).

## Required gates

| Gate | Result | Evidence |
|---|---|---|
| Source manifests and lockfiles | PASS | `cargo metadata --locked`; no conflict markers |
| Locked build and tests | PASS | Pinned Rust 1.100.0: debug/release workspace build and test, format, strict Clippy |
| `.mn` language conformance | PASS | `scripts/verify.py`, `verify_install.py`; English/Mongolian aliases retained |
| Dependency advisories | PASS | Standalone `cargo-audit 0.22.1` scanned root/fuzz lockfiles; 0 findings |
| SBOM and license inventory | PASS | `scripts/release/inventory.py`, `check_sbom.py` |
| Fuzzing | PASS | Five targets, 5,000 runs each, no crash artifact |
| Miri | PASS | 50 passed, 3 ignored |
| ASan stress | PASS | 3 tests |
| LSP transport regression | PASS | unit plus `scripts/phase22_protocol.py` |
| Workflow policy | PASS | `scripts/security/check_workflows.py` |
| Native OpenVINO CPU | PASS / PARTIAL | C09 SDK-backed tests passed 13/13; separate external-fixture live run passed CPU inference, cache/session reuse, eight concurrent requests, bad-cache recovery, and cooperative cancellation. Python static/dynamic/INT8 conformance passed against ONNX references. |
| OpenVINO physical GPU | PASS, bounded | OpenVINO Add inference passed on enumerated `GPU.0` Intel UHD iGPU and `GPU.1` NVIDIA RTX 4050 dGPU; generic `GPU` alias also resolved and passed. This is not broad backend qualification. |
| OpenVINO NPU | NOT QUALIFIED | No Intel NPU hardware/plugin execution evidence |
| OpenVINO distributed service | PASS, bounded, 1 host | `tools/openvino/distributed_worker.py` + `distributed_conformance.py`: mTLS two worker processes on 127.0.0.1, exact output, digest/schema/oversized/rogue-cert rejection, deadline error with healthy follow-up, disconnect cancellation, 16 concurrent requests. Multi-host, sharding, distributed cache/training not implemented. See `DISTRIBUTED_AI_ARCHITECTURE.md`. |
| Physical CUDA | PASS, bounded, C13 re-executed | RTX 4050 Laptop GPU, driver `620.85.02`, CUDA 13.5.79/NVRTC 13, `compute_89`; English/Mongolian parity, f64 elementwise/sum, rectangular matmul, malformed protocol, bounded failures, cleanup, and `compute-sanitizer` checks passed for documented workloads. See `C13_BUILD_VERIFICATION.md`. |
| WebGPU | BLOCKED | C13 worker probe/conformance could not start because Python `wgpu` is not installed; no current adapter evidence. Historical bounded lavapipe evidence remains separate. |
| MLIR | PASS / PARTIAL | LLVM/MLIR 19.1.7 current toolchain; Phase 16/17/18 and runner differential pass for bounded Linux x86-64 CPU scope |
| Cross-platform archives | `BLOCKED / PARTIAL` | C15 host Linux GNU archive passed two-build reproducibility, checksum, installer, examples, and CLI checks. Compile-only checks passed for AArch64 Linux GNU, WASI, and macOS x86_64/AArch64. Musl/MSVC targets are not installed locally; Apple archive linking is blocked by missing Apple linker/sysroot; foreign runtime and hosted execution remain not executed. See `C15_BUILD_VERIFICATION.md`. |
| Offline package graph | `PASS / BOUNDED` | C16 exact-version local path/unpacked registry graph passed 11 resolver/integration tests plus fresh lock/verify/build/bytecode/exec/test evidence. Public registry, network, archive, signatures, yanking, and provenance are not implemented. See `C16_BUILD_VERIFICATION.md`. |
| Artifact signing | PASS, development candidate, bounded | Dedicated notebook Ed25519 key (private key outside repo, `~/.local/share/mongolia-release/`, never committed); public key in `scripts/release/allowed-signers`, fingerprint `SHA256:sJ0DbmwMmMcksR2FketM/9gFUBHDpRVu3jve0TtAhE8` must be confirmed on an independent channel. Local signed candidate + tamper/foreign-signer negative tests pass. This is not a v1.0 signed release; GitHub OIDC attestation remains separate. |
| Hosted CI | BLOCKED (account billing lock) | GitHub-hosted jobs fail before start: `The job was not started because your account is locked due to a billing issue` (annotation retrieved 2026-12-13/14). Notebook `act` run of `rust.yml` build+test passed locally; that is not hosted evidence. See `NOTEBOOK_CI.md`. |

C16 qualification note

The package driver is an offline development tool, not a public package manager. It records raw manifest/source hashes in `mn.lock`, rejects unsafe source graph inputs, stages verified bytes in a temporary directory, and bounds compiler subprocesses. It does not authenticate package authors or sandbox supplied compiler/test programs.

## C15 qualification note

The C09 Python OpenVINO conformance harness passed in an isolated local Python environment with NumPy/ONNX and an external OpenVINO 2025.4.0 wheel. It generated static, dynamic, and INT8 synthetic fixtures and compared results with ONNX reference values. A separate live run with external `/tmp/mn-openvino-live/add.xml` and `heavy.xml` fixtures passed CPU inference, cache/session reuse, eight concurrent requests, bad-cache recovery, and cooperative cancellation. Bounded GPU inference passed on `GPU.0` and `GPU.1`. Distributed OpenVINO is now implemented as a bounded single-host two-process mTLS service (see `DISTRIBUTED_AI_ARCHITECTURE.md`); hosted CI is blocked by the account billing lock, notebook CI passed locally, and a development-candidate signing key is registered (`scripts/release/allowed-signers`) pending independent-channel fingerprint confirmation. Multi-host distributed behavior, cross-platform runtime, NPU execution, and hosted provenance remain open.

## Decision

`RELEASE GATE: HOLD`.

Local compiler, `.mn`, and C15 Linux x86-64 archive evidence is current within its stated scope. C09 host-runtime checks and bounded OpenVINO CPU/GPU checks are current within their SDK scope. C15 compile-only checks for foreign targets are not evidence for hosted CI, foreign target runtime/archive behavior, Intel NPU execution, or GitHub OIDC provenance. The bounded distributed service and development-candidate signature do not lift this gate.
