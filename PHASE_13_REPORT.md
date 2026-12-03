# Phase 13 · Mongolia 0.2.0-dev.3

**Decision.** The Phase 13 subset passes the local Linux engineering gates. Keep the development version. Native Windows and macOS execution, hosted CI and maintainer release review remain open.

The dedicated phase-13-recovered branch descends from the clean recovered Phase 12 commit 006ac2809e58c3544a1fd56b25ab17185e13641f, whose parent is the verified Phase 11 GitHub commit 466302e4f058bca55abc6851274918bbe49342a5. The original local-only 9861455 tree was unavailable. All baseline comparisons here use the recovered tree. verification/phase13/parent.txt and baseline.log record its identity, tests and performance probe.

| Delivered | Verified behavior |
|---|---|
| Generic functions and nominal types | Explicit and inferred scalar arguments, one-field records with field access, two-variant enums with a common scalar payload and exhaustive named-handler matches. Different declarations with identical fields remain distinct types. |
| Traits | Local required unary methods, concrete implementations, duplicate-impl detection, bounds and static dispatch. |
| Modules and projects | Local nested module paths, aliases, namespace re-exports, typed cross-module calls, private name rejection, cycle and duplicate detection, library checking, executable projects and ordered project tests. |
| Collections and error handling | Fixed integer arrays, immutable vectors, maps, sets, integer Option/Result, checked division, propagation bindings, sequence iteration with a named callback. Strings expose both byte and scalar counts. |
| Tensors and AD preparation | Checked f64 matrix operations, transpose, sum, dimensions, fixed constructors. HIR summaries expose primal operation IDs and transitive print effects. |
| Backends and distribution | Reference AST, typed HIR, MIR and MNVM share type rules and primitives. MNBC 2 supports extensions. The Phase 12 corpus still emits MNBC 1. Linux x86-64 GNU installation package and full source archive are prepared. |

The implemented subset and proposed work are specified in GENERICS_SPECIFICATION.md, TRAIT_SYSTEM_SPECIFICATION.md, MODULE_SYSTEM_SPECIFICATION.md, PROJECT_MANIFEST_SPECIFICATION.md, STANDARD_LIBRARY_SPECIFICATION.md, COLLECTIONS_SPECIFICATION.md, ERROR_HANDLING_SPECIFICATION.md and TENSOR_LIBRARY_REFERENCE.md. LANGUAGE_SPECIFICATION.md describes syntax; COMPILER_ARCHITECTURE.md and CLI_REFERENCE.md describe compiler and command behavior. The existing two-crate workspace and dependency graph are retained.

TEST_VERIFICATION_REPORT.md, DIFFERENTIAL_TEST_REPORT.md, SECURITY_VERIFICATION_REPORT.md and PERFORMANCE_COMPARISON.md report local results. COMPATIBILITY_REPORT.md and KNOWN_LIMITATIONS.md define the release boundary. The 50-area matrix has a Phase 13 delta. AUTODIFF_READINESS_REPORT.md and PHASE_14_EXECUTION_PLAN.md define the verified inputs and the remaining AD work. No remote release operation was performed.
