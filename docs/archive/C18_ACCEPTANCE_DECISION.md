# C18 Acceptance Decision - Compiler security and formal correctness

**Decision:** `ACCEPTED FOR BOUNDED SECURITY EVIDENCE (HOLD for v1.0)`
**Verification date:** 2026-12-13 UTC
**Release gate:** `HOLD`

## Accepted

- Unsafe inventory: `mn-core`/`mn-lsp`/`mn-train` forbid unsafe; remaining unsafe sites live only in `mn-backend-openvino` (FFI) and `mn-cli` native runtime, each documented at the call site.
- Production code contains no `panic!`/`todo!`/`unimplemented!` outside `#[cfg(test)]` (the one `panic!` in `crates/mn-core/src/frontend/project.rs` is test-only).
- Resource limits enforced via `E_LIMIT`: source size, steps, depth, elements, output, tensor bytes, AD expansion — all surfaced as `Result` errors, never panics on user input.
- Fuzz targets present for lexer, parser, runtime, bytecode, project (`fuzz/fuzz_targets/`). Bytecode decode asserts encode round-trip.
- Workflow policy gate passes (`scripts/security/check_workflows.py`).

## Not accepted / NOT_EXECUTED locally

- Bounded `cargo fuzz` runs: `cargo-fuzz` binary absent in this environment → runs are `NOT_EXECUTED` here; targets compile in CI.
- Miri full suite: binary/ toolchain present (`cargo miri` available); last recorded suite result in `RELEASE_QUALIFICATION.md` stands; not re-run in this pass.
- ASan/TSan native runs: not re-run in this pass.

## Evidence

- `scripts/c18_security.py` → `verification/c18/C18_SECURITY_CONFORMANCE.json`
- `SECURITY_TEST_MATRIX.md`, `RELEASE_QUALIFICATION.md`
