# C08 Interoperability Report — Private C ABI v1

## Findings reproduced

### C08-N1 — ABI statuses were implicit

`mn_native_run_v1` returned raw integers while the ABI documentation did not provide a shared C declaration or named status contract. That left independent consumers to duplicate assumptions.

**Remediation:** add `crates/mn-cli/src/native/native_abi_v1.h` with named status values and use the same header in the bridge and independent C/C++ fixtures.

### C08-N2 — Invalid bridge state was not rejected explicitly

A null trap pointer or nested synchronous invocation could reach the recovery setup with no defined ABI result. Generated code is trusted, but a paired boundary should fail before entering it when its call contract is invalid.

**Remediation:** return `MN_NATIVE_ABI_ERROR` for null trap pointers and active nested calls. Valid calls clear all three trap slots before entry.

### C08-N3 — Rust launcher collapsed ABI errors into language traps

The launcher treated every nonzero bridge status as a source trap, which could misreport a boundary failure as a language diagnostic.

**Remediation:** distinguish `MN_NATIVE_TRAP` from `MN_NATIVE_ABI_ERROR`; ABI errors exit with code 2 and `Native ABI error`.

## Result

C08-R1 now has a checked private C ABI contract with:

- C11 and C++20 header consumers;
- explicit success, trap, and ABI-error statuses;
- null and nested-call rejection;
- trap payload reset and preservation;
- no-warning bridge compilation;
- native/MNVM differential coverage retained;
- unchanged default workspace behavior.

The feature remains `IMPLEMENTED_PARTIAL`. This is paired development ABI evidence, not a public stable FFI or general interoperability release.
