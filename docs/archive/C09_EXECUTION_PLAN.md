# C09 Execution Plan — Bounded OpenVINO Host Concurrency

**Phase:** C09-R1
**Scope:** Existing host-side OpenVINO runtime only
**Verification baseline before C09:** `4ef3433de67afb0fb9621398b16f26b061be315e`
**Branch:** `security-remediation-20261209`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Workspace:** `0.4.0-dev.3`
**Release gate:** `HOLD`

## Decision boundary

C09 does not add source-level concurrency syntax. `SPEC.md` still does not support `thread`, `async/await`, atomics, ownership, or structured concurrency. The accepted scope is the existing optional `mn-backend-openvino` host adapter and its request/session lifecycle.

The bounded request path is:

```text
validated host request
  -> one absolute deadline
  -> request admission
  -> device discovery
  -> serialized cache/session compilation
  -> serialized call on a cached session
  -> native async inference with cooperative cancellation
  -> request drain and owned cleanup
```

## Root causes addressed

1. `submit_with_options` created an operating-system thread before request admission, allowing unbounded parked workers.
2. Timeout values were recomputed at each stage, allowing the effective request budget to restart.
3. Blocking limiter, cache, and per-session mutex waits could not observe cancellation or timeout.
4. Native timeout accounting accumulated requested poll durations instead of monotonic elapsed time.
5. Native cancellation/timeout cleanup must drain the request before its resources are released.

## Implemented controls

- A single monotonic Rust `Deadline` is shared across admission, device discovery, cache/session handling, and inference.
- Request admission occurs before `submit_with_options` creates a worker thread.
- Admission, cache, and per-session locks poll with bounded intervals and honor cancellation/deadline checks.
- The request limiter remains bounded at four concurrent requests.
- The session cache remains bounded at sixteen entries and serializes compilation for a cache identity.
- Each cached native session still serializes one inference call at a time.
- Native timeout tracking uses `CLOCK_MONOTONIC` and actual elapsed time.
- Native cancellation/timeout paths cancel and drain before returning.
- Native model compilation remains non-interruptible through the available C API; a cancelled/expired caller does not publish a newly compiled session.
- The timeout regression test verifies that the native budget shrinks after time has elapsed.

## Deferred or unqualified

- Source-level `thread`, `async/await`, atomics, and structured concurrency.
- Hard interruption of OpenVINO model compilation or inference.
- Physical Intel GPU and NPU execution.
- OpenVINO cancellation/load qualification with supplied live model fixtures in this run.
- Persistent sessions across processes or hosts.
- Distributed OpenVINO service behavior, retry protocol, and multi-node cache coordination.
- Hosted GitHub Actions runtime evidence.
- Windows, macOS, AArch64, and WASM runtime qualification.
- Artifact signing and hosted provenance.

## Acceptance gates

- Focused OpenVINO SDK build/test/Clippy pass with no failures.
- Direct SDK-backed C bridge compilation passes with warnings treated as errors.
- Workspace locked debug/release build and test gates pass.
- All-features workspace tests and strict Clippy pass with the external OpenVINO SDK.
- Deadline, timeout, lock cancellation, and request-admission regressions are executable.
- Documentation and machine-readable status preserve the bounded scope.
- Live, hardware, hosted, distributed, and signing gates remain explicitly open rather than being converted to PASS.
