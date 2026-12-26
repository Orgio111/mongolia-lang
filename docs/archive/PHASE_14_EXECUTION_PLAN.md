# Phase 14 engineering sequence
1. Freeze the verifier boundary and reproduce the Phase 13 compatibility corpus on each target. Resolve open release gates in V0.2.0_RELEASE_READINESS.md independently of enabling AD.
2. Lower the verified pure scalar subset to ordered typed IR. Test each permitted and rejected HIR operation and every call edge. Enforce effect and recursion policies before transformation.
3. Add JVP for f64 scalar arithmetic. Test against closed-form derivatives and scaled central differences on seeded smooth inputs, including primal failure and domain boundaries.
4. Add scalar-output reverse mode and typed adjoint accumulation. Require forward/reverse dot-product identities, repeated-use gradients and peak tape limits.
5. Admit transpose, reduction and statically compatible matmul after shape-level proofs and independent tensor references. Verify each transformed program against the reference backend and MNVM, record numerical tolerances and runtimes. Publish AD syntax only after bilingual conformance and resource-failure testing.
