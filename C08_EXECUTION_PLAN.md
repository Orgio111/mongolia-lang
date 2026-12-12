# C08 Execution Plan — Bounded C ABI Interoperability

**Phase:** C08
**Scope:** C08-R1, private paired C ABI hardening and consumer qualification
**Verification baseline before C08:** `5f5d9437d5e5f980be05bc726f170966e8078d0e`
**Branch:** `security-remediation-20261209`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Decision boundary

The repository has one executable interoperability boundary that is real and testable: the optional Linux x86-64 native AOT runtime bridge. C08 qualifies and hardens this private, paired C ABI. It does not claim public FFI, stable shared-library output, user callbacks, ownership syntax, or cross-platform ABI support.

Accepted pipeline:

```text
validated Mongolia source
  -> bounded MIR/MLIR
  -> generated module
  -> private C11 bridge + Rust launcher
  -> Linux x86-64 PIE
```

## Included

1. Add a single C/C++-compatible header for the private ABI v1 status and function contract.
2. Return explicit `MN_NATIVE_OK`, `MN_NATIVE_TRAP`, and `MN_NATIVE_ABI_ERROR` statuses.
3. Reject null trap pointers and nested synchronous invocations before generated code runs.
4. Clear the borrowed three-slot trap record at the start of each valid invocation.
5. Preserve trap recovery and output transaction semantics for the existing native launcher.
6. Embed the header into native staging output so generated builds use the same contract.
7. Add independent C11 and C++20 consumer fixtures for status, trap payload, reset, null input, and nested-call behavior.
8. Run focused Rust tests, strict Clippy, C/C++ warning-as-error checks, Phase 16/17 differential suites, and workspace regression.

## Deferred by design

- Public stable FFI or released ABI compatibility promises.
- User-defined extern functions, callbacks, callback lifetime transfer, and async calls.
- Ownership/borrowing syntax and general resource handles.
- Shared-library/static-library generation for user modules.
- C++ ABI exposure; C++ is only an independent C-header consumer test.
- Cross-platform ABI qualification.
- Native lowering outside the bounded C07 subset.
- OpenVINO public embedding, distributed service protocol, and physical Intel GPU/NPU qualification.

## Acceptance gates

- C11 and C++20 consumers compile with `-Wall -Wextra -Werror` and execute successfully.
- Native bridge rejects null/nested calls with `MN_NATIVE_ABI_ERROR` and preserves trap payloads.
- Feature-enabled Rust build/tests/Clippy pass under Rust `1.100.0`.
- Phase 16 MLIR and Phase 17 native differential suites pass, including the new ABI consumers.
- Default workspace regression remains independent of MLIR/native feature requirements.
- Documentation and machine-readable status describe the private bounded ABI accurately.
- Release remains `HOLD` for hosted CI, cross-platform runtime, hardware, signing, provenance, and unsupported public ABI scope.
