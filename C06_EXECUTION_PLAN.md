# C06 Execution Plan — Bounded Standard Library Contract

**Phase:** C06
**Scope:** C06-R1, standard-library contract hardening and backend parity
**Baseline:** `9f88fc60ca49936fd0d82855fecb4f7c9c2afa65`
**Branch:** `security-remediation-20261209`
**Release gate:** `HOLD`

## Decision boundary

The current Mongolia source language has a small compiler-owned standard library. C06-R1 qualifies that existing surface; it does not attempt to create the complete generic portable library described by the long-term compiler prompt.

The accepted surface is:

- `std::core`: `identity<T>` and `assert(bool)`;
- `std::math`: `square(i64)` and `square(f64)`;
- `std::collections`: integer arrays/vectors, persistent integer maps and sets, bounded range/fold operations;
- `std::string`: UTF-8 byte and Unicode scalar counts;
- `std::error`: fixed integer `Option`/`Result` constructors, queries, recovery, codes and checked division;
- `std::tensor`: fixed positive rank-2 CPU `f64` operations;
- `std::nn`: the fixed seven-parameter CPU `f64` training/inference surface documented in `NEURAL_NETWORK_API.md`.

## Included

1. Exercise every currently documented public standard-library operation.
2. Compare reference execution, optimized MNVM, unoptimized MNVM and MNBC round-trip execution.
3. Verify English and Mongolian import/call parity for the supported surface.
4. Verify deterministic collection limits, checked integer overflow, assertion failure and checked-division errors.
5. Verify invalid collection, error, tensor, neural-network and unimplemented-module inputs return controlled diagnostics.
6. Keep the standard library immutable and bounded under the existing runtime contracts.
7. Update specifications and machine-readable status with exact C06 evidence.

## Deferred

- Generic `Vec<T>`, `Map<K,V>`, `Set<T>`, iterators and user-defined collection protocols.
- `std::io`, `std::fs`, `std::path`, `std::time`, `std::random` and `std::convert`.
- Package-provided or registry-provided standard-library modules.
- Source-level ownership, borrowing, mutation, async or resource handles.
- N-dimensional tensors, dynamic shapes, views, broadcasting and device ownership.
- Native GPU, OpenVINO and cross-platform standard-library qualification.

## Acceptance gates

- One focused C06 test covers the documented public surface.
- Supported operations match across reference, both MNVM optimization modes and MNBC round trips.
- Bilingual supported imports produce equivalent results.
- Limit, overflow, assertion, shape and type failures return stable diagnostics.
- Existing workspace tests, formatting and strict Clippy remain clean.
- Documentation states exact bounded semantics and planned modules.
- Release remains `HOLD` for hosted CI, target runtime, physical device, signing and provenance gates.
