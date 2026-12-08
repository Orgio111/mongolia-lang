# Phase 14 · Mongolia 0.3.0-dev.1

The first-order CPU differentiation subset passes the Phase 14 acceptance gate on Linux x86-64. Its starting point was the clean Phase 13 commit af21acb43f472473bbc1272f7f79bf5caef65c5d. The phase branch is phase-14-autodiff.

A unary scalar or static matrix function can be differentiated using grad, JVP or VJP. Real arithmetic, acyclic calls, rank-two matrix multiplication, tensor literals, transpose and sum have typed rules. The compiler generates a flat derivative function used by both the reference interpreter and the verified bytecode pipeline. Phase 14 introduces two internal tensor primitives for reverse mode and retains the older bytecode encodings when possible.

The bilingual energy examples compute the loss 25.0 and gradient [[6.0, 8.0]] at [[3.0, 4.0]]. Independent numerical oracles, backend comparisons, bytecode round trips and rejection tests passed. The performance report includes both unchanged Phase 13 controls and the cost of the differentiated workloads. See TEST_VERIFICATION_REPORT.md and verification/phase14 for command-level evidence.

## Review and continuation

Read AUTODIFF_SPECIFICATION.md, DIFFERENTIABLE_IR.md, GRADIENT_RULE_REGISTRY.md and AUTODIFF_MEMORY_MODEL.md for invariants and limits. AD_API_REFERENCE.md contains a tested example. NUMERICAL_GRADIENT_VALIDATION.md describes independent checks. SECURITY_REVIEW.md details the decoder and resource boundaries. KNOWN_LIMITATIONS.md includes unavailable language constructs. Use git diff af21acb...phase-14-autodiff for the complete change set.

Development remains on a dedicated branch. To return to the baseline, build af21acb in a separate checkout; keep source files that use derivative calls and MNBC 3 images with the Phase 14 toolchain. Stable releases are independent. The next engineering gate is deterministic end-to-end training as specified in PHASE_15_EXECUTION_PLAN.md.
