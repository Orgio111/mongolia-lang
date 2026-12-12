# C13 Execution Plan - Bounded GPU and Device Qualification

**Phase:** C13
**Scope:** existing CUDA worker and native WebGPU transpose worker only
**Verification date:** 2026-12-13 UTC
**Branch:** `security-remediation-20261209`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Purpose

C13 qualifies existing device execution paths. It does not implement a general GPU compiler, new device backends, N-dimensional device tensors, or source-level ownership/concurrency semantics.

## Accepted bounded contract

- CUDA worker uses the existing MNG1 protocol and strict `f64` kernels.
- Physical CUDA qualification runs on the named NVIDIA device when the external CUDA driver/toolkit is available.
- CUDA covers elementwise arithmetic, rectangular matrix multiplication, sum, malformed request rejection, bounded payload failure, device selection failure, cleanup, and VM parity.
- WebGPU remains a separate transpose-only worker. Its qualification is environment-dependent on Python `wgpu` and a Vulkan adapter.
- Device workers publish only validated output and convert worker failures to `E_CUDA` or `E_WEBGPU`.

## Gates

1. Build workspace debug and release with locked dependencies.
2. Run the existing host CUDA driver-double script.
3. Compile the CUDA worker and `compute_89` PTX with the external CUDA toolchain.
4. Run physical RTX 4050 VM parity for English and Mongolian matmul, rectangular matmul, elementwise operations, sum, and partial-block data.
5. Run `compute-sanitizer` on physical CUDA operations.
6. Exercise malformed CUDA protocol requests and controlled budget/device failures.
7. Probe WebGPU and run its conformance harness only when `wgpu` is installed; otherwise record `BLOCKED`.
8. Run workspace metadata, tests, formatting, and strict Clippy.
9. Update status, limitations, release qualification, and machine-readable evidence.

## Explicit non-goals

- General CUDA/LLVM/MLIR GPU lowering.
- `f32`, persistent device residency, stream overlap, context reuse, device-loss recovery, or performance qualification.
- Physical Intel NPU qualification.
- Browser WebGPU or physical WebGPU qualification.
- Distributed OpenVINO service behavior.
- Artifact signing, hosted provenance, hosted CI, or cross-platform runtime.

## Acceptance

C13 is accepted only for the bounded lanes whose commands and outputs are recorded in `C13_BUILD_VERIFICATION.md`. A blocked external tool must remain `BLOCKED`, not be converted to `PASS` by a static check.
