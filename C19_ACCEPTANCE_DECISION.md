# C19 Acceptance Decision - Universal performance qualification

**Decision:** `ACCEPTED FOR BOUNDED LOCAL BENCHMARKS (Linux x86-64, debug profile)`
**Verification date:** 2026-12-13 UTC
**Release gate:** `HOLD`

## Accepted

- Reproducible methodology per `benchmarks/README.md`: timed subprocesses, warmup discarded, median/p5/p95/mean/sd, environment recorded (CPU, platform, Cargo.lock hash, git HEAD).
- Cases measured: process startup, `mn check` on frontend fixture, interpreter `.mn` runs (hello/functions/matmul), VM runs (matmul/scalar), AD energy fixture, MLP training fixture.

## Not accepted

- Cross-language rankings (Rust/C++/Python/NumPy/Julia/PyTorch/JAX) — no equivalent-algorithm harness in this pass; numbers must not be cited as superiority claims.
- Release-profile, PGO/LTO, hardware-counter, ARM/GPU numbers — remain separate experiments per `KNOWN_LIMITATIONS.md`.
- GPU/accelerator performance claims.

## Evidence

- `scripts/c19_benchmark.py` → `verification/c19/C19_BENCHMARK_CONFORMANCE.json`
- Historical baselines: `BENCHMARK_BASELINE.md`, `verification/c10/`
