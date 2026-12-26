# C15 Acceptance Decision - Cross-platform compiler

**Decision:** `ACCEPTED FOR BOUNDED CROSS-TARGET COMPILE AND LINUX HOST PACKAGE QUALIFICATION`
**Verification date:** 2026-12-13 UTC
**Source baseline:** `c639fabe7067bd96e84c54a855d35aa5438d895b`
**Host:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Accepted

C15 accepts the following bounded evidence:

- Locked workspace compile checks passed for installed `aarch64-unknown-linux-gnu`, `wasm32-wasip1`, `x86_64-apple-darwin`, and `aarch64-apple-darwin` targets.
- Linux x86-64 GNU release packaging passed two independent byte-identical builds.
- Host archive checksums, build metadata, installer behavior, bilingual examples, negative diagnostics, and CLI exit statuses passed.
- Workflow security policy, root/fuzz advisory scans, Python syntax, and whitespace checks passed.

## Not accepted as runtime support

C15 does not qualify:

- Windows runtime or MSVC archive.
- macOS runtime or archive.
- AArch64 Linux runtime.
- WASI runtime.
- Hosted GitHub Actions execution.
- Artifact signatures or hosted provenance.

## Blockers

- Linux musl and Windows MSVC Rust target libraries are not installed locally.
- Apple archive linking requires an Apple linker and macOS SDK unavailable on this Linux host.
- No target emulator or native foreign host was available for runtime execution.
- Hosted workflow evidence was not run.
- No authorized signing key or hosted attestation was supplied.

## Release decision

C15 is a bounded development-phase acceptance only. Keep:

```text
RELEASE GATE: HOLD
```

Evidence: [`C15_BUILD_VERIFICATION.md`](C15_BUILD_VERIFICATION.md), [`verification/c15/C15_PLATFORM_CONFORMANCE.json`](verification/c15/C15_PLATFORM_CONFORMANCE.json).
