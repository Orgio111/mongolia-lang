# NEXUS Dependency Graph (N00)

```mermaid
graph TD
    A[N00 Audit] --> B[N01 Numeric types]
    B --> C[N02 N-dim tensor engine]
    C --> D[N03 Buffer ownership & views]
    D --> E[N04 while · collections · std math/random/io]
    E --> F[N05 Neural primitives]
    F --> G[N06 Reusable AD]
    G --> H[N07 Compile-once training runtime]
    H --> I[N08 CPU SIMD dispatch]
    H --> J[N09 Persistent CUDA + cuBLASLt]
    I --> K[N10 BF16/FP16 mixed precision]
    J --> K
    H --> L[N11 Streaming dataset engine]
    L --> M[N12 MNMF format]
    M --> N[N13 Raw-byte baseline]
    N --> O[N14 NEXUS Reflex in .mn]
    O --> P[N15 Global Core fixed-patch]
    P --> Q[N16 Dynamic patching]
    P --> R[N17 Counterfactual router]
    P --> S[N18 Exact-byte memory]
    P --> T[N19 Compiler-guided features]
    P --> U[N20 NEXUS Nano training]
    U --> V[N21 Post-training / SFT]
    U --> W[N22 INT8/INT4 quantization]
    W --> X[N23 Distillation · QAT]
    U --> Y[N24 Inference optimization]
    U --> Z[N25 Advanced research]
    J --> AA[N26 Backend interop]
    K --> AB[N27 Comprehensive audit]
    Y --> AB
    Z --> AB
    AA --> AC[N28 Release candidate]
    AB --> AC
```

## Critical path (shortest sound route to NEXUS Smoke)

`N00 → N01 → N02 → N03 → N04 → N05 → N06 → N07 → N08.1–N08.3 (CPU ref+AVX2) →
N11 (tiny corpus) → N13 (overfit) → N14 → N15 (Smoke in .mn)`.

N09/N10 run in parallel once N07's buffer contract is frozen; CUDA never
gates the CPU-correctness spine (no silent GPU→CPU fallback per §3).

## Invariants preserved at every edge

- MNBC 1 reader compatibility; MNBC 2 decode verification (`AGENTS.md:1`).
- Bilingual EN/MN keywords map to one canonical token path (`AGENTS.md:9-11`).
- Result-diagnostics only; checked allocation arithmetic; no panic on user input.
- `mn ai` commands ship only after the underlying capability passes its gate.
