# C13 Acceptance Decision - Bounded GPU and Device Qualification

**Decision:** `ACCEPTED FOR BOUNDED PHYSICAL CUDA SCOPE`
**Verification date:** 2026-12-13 UTC
**Source baseline before C13 evidence:** `b44a577b829b1b614bc820a563cb9472e15fe401`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Accepted

The existing strict-f64 CUDA worker is qualified on the named local device for the recorded scope:

- NVIDIA GeForce RTX 4050 Laptop GPU, driver `620.85.02`, compute capability `8.9`.
- External CUDA `13.5.79` and NVRTC-generated `compute_89` PTX.
- English and Mongolian VM parity.
- Elementwise add/subtract/multiply/divide, rectangular matmul, and sum.
- Partial-block element workload, malformed/truncated/extra protocol data, bounded payload failure, invalid device selection, and no-stdout failure behavior.
- Physical `compute-sanitizer` memcheck with zero reported errors for recorded workloads.
- Existing CPU driver-double regression and concurrent independent worker checks.

The repository script `tools/cuda/check_host.sh` is executable after C13 mode correction.

## Blocked or unqualified

- WebGPU conformance is `BLOCKED`: Python `wgpu` is absent in the current environment, so no adapter or worker execution evidence exists.
- General GPU backend remains partial. No f32, persistent residency, stream overlap, context reuse, device-loss, or performance claim is made.
- NPU, distributed OpenVINO service behavior, hosted CI, cross-platform runtime, signing, and provenance remain unqualified.

## Evidence

- `C13_BUILD_VERIFICATION.md`
- `verification/c13/C13_GPU_CONFORMANCE.json`
- `tools/cuda/check_host.sh`
- `tools/cuda/README.md`
- `GPU_CAPABILITY_MATRIX.md`

## Release decision

C13 is accepted only as a bounded local physical CUDA qualification. It does not change the release decision:

```text
RELEASE GATE: HOLD
```
