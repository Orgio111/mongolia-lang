# C09 Acceptance Decision — Bounded OpenVINO Host Concurrency

**Decision:** ACCEPTED FOR BOUNDED LOCAL HOST-RUNTIME SCOPE
**Scope:** C09-R1 request admission, deadline propagation, cancellation-aware waits, and monotonic native timeout handling
**Branch:** `security-remediation-20261209`
**Verification baseline before C09:** `4ef3433de67afb0fb9621398b16f26b061be315e`
**Verification date:** 2026-12-12
**Target:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Accepted

C09 fixes the verified host-side concurrency defects in the existing optional OpenVINO adapter without widening the Mongolia source language:

- request admission occurs before worker-thread creation;
- one absolute timeout budget is carried through all cancellable host stages;
- limiter, cache, and session waits observe cancellation and timeout;
- the four-request global bound and sixteen-entry cache bound remain enforced;
- native timeout accounting uses monotonic elapsed time rather than requested poll durations;
- cancellation and timeout drain native requests before returning;
- newly compiled sessions are not published after a caller deadline/cancellation expires;
- regression tests cover deadline reuse, native budget reduction, lock cancellation/timeout, request admission cancellation, device alias resolution, and unavailable-device rejection.

## Evidence executed

```text
cargo check --locked -p mn-backend-openvino --features sdk: PASS
cargo test --locked -p mn-backend-openvino --features sdk -- --nocapture: PASS (13 passed, 0 failed, 1 ignored)
cargo clippy --locked -p mn-backend-openvino --features sdk --all-targets -- -D warnings: PASS
OpenVINO bridge direct C11 compile with -Wall -Wextra -Werror: PASS
cargo test --workspace --all-features --locked: PASS
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings: PASS
cargo test --workspace --locked: PASS
cargo test --workspace --release --locked: PASS
cargo fmt --all -- --check: PASS
git diff --check: PASS
```

## Not claimed

The default live model test remains ignored because fixtures are not committed, but a separate run with external `/tmp/mn-openvino-live/add.xml` and `heavy.xml` fixtures passed CPU inference, cache/session reuse, eight concurrent requests, bad-cache recovery, and cooperative cancellation. The Python conformance harness passed with an isolated local NumPy/ONNX environment and an external OpenVINO 2025.4.0 wheel using static, dynamic, and INT8 synthetic fixtures. Bounded Add inference passed on enumerated OpenVINO `GPU.0` (Intel UHD iGPU), `GPU.1` (NVIDIA RTX 4050 dGPU), and the generic `GPU` alias. Intel NPU, hosted CI, distributed service, cross-platform runtime, signing, and hosted provenance evidence remain unclaimed.

The available OpenVINO C API remains cooperative: model compilation and the native request are not forcibly interrupted. A cancellation/timeout request is drained before resources are released, but a caller can remain blocked until the native API returns.

C09 also does not implement source-level `thread`, `async/await`, atomics, ownership, borrowing, or structured concurrency. Those remain outside the supported `SPEC.md` subset.

## Decision

C09-R1 is accepted for bounded local host-runtime development. The OpenVINO feature remains `IMPLEMENTED_PARTIAL`, and the release decision remains:

```text
RELEASE GATE: HOLD
```
