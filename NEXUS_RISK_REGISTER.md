# NEXUS Risk Register (N00)

| ID | Risk | Likelihood | Impact | Mitigation (owner phase) |
|---|---|---|---|---|
| R1 | Env hazard: global `-Ctarget-cpu=native` + sccache masks dispatch bugs / breaks reproducibility | HIGH | HIGH | Isolated env for all builds; never global native; document in audit (N00 done) |
| R2 | Causal leakage via future patch boundaries or KV-cache off-by-one | MEDIUM | CRITICAL | §14 mandatory suite: prefix invariance, future-byte perturbation, teacher-forced≡incremental parity (N14–N15 gates) |
| R3 | AVX-VNNI operand semantics error (unsigned×signed, zero-point compensation, INT32 overflow) | MEDIUM | HIGH | Scalar reference first; documented bounds proof per kernel; differential vs scalar/AVX2 (N08.5) |
| R4 | BF16 instability (loss spikes, silent NaN) | MEDIUM | HIGH | FP32 master weights + finite checks + FP32-reference loss parity gate (N10) |
| R5 | VRAM oversubscription on 6 GB card (cuBLAS workspace surprise) | HIGH | HIGH | Admission control ≤5 GiB, measured peak, workspace accounting (N09/N10) |
| R6 | RAM/swap thrash during data prep (swap already 14 GiB used) | HIGH | MEDIUM | Streaming only; bounded prefetch; ≤10 GiB budget (§9.2) |
| R7 | Silent GPU→CPU fallback hides misconfiguration | MEDIUM | HIGH | §3 rule: explicit backend selection, failures surface as diagnostics (N09) |
| R8 | Router route-collapse / gain-predictor miscalibration | MEDIUM | MEDIUM | Budget regularization, calibration eval, forced-boundary refresh (N17) |
| R9 | MNMF parser unsafe on malformed files (overflow, overlapping ranges, truncation) | MEDIUM | HIGH | Checked arithmetic, overlap validation, fuzz suite; no code exec from model files (N12) |
| R10 | MNBC incompatibility introduced while extending tensors | LOW | HIGH | AGENTS.md rule: preserve MNBC1 reader; decode-verify MNBC2; dual-interpreter tests (all phases) |
| R11 | Bilingual semantic drift between EN/MN keywords | LOW | HIGH | One canonical token path; bilingual test pairs per feature (all phases) |
| R12 | Scope explosion: 29 phases, each gate-blocking | HIGH | MEDIUM | Critical-path discipline (§Implementation plan): Smoke first; research behind flags |
| R13 | Thermal throttling invalidates benchmark claims | MEDIUM | MEDIUM | Sustained-run measurement + thermal telemetry recording (§27); label short-burst numbers |
| R14 | Dataset license/contamination | LOW | HIGH | Provenance manifests, dedup, benchmark-exclusion sets (N11) |
| R15 | FP semantics drift: FMA/contraction changes results vs strict reference | MEDIUM | MEDIUM | Explicit strict vs optimized numeric modes; parity tolerances documented (N08.4) |

**Blocking risks (gate the whole program):** R2 (causality), R9 (model-file
security), R10 (MNBC compat). Any of these failing = phase does not ship.
