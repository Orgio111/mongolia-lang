# Phase 18 · CPU optimization and performance validation

Development branch phase-18-cpu-optimization descends directly from Phase 17 commit 81ae3333374b83a114a634621b7cdf10c94660e3. The workspace version is 0.4.0-dev.3. Existing source and bytecode entry points retain their contracts.

| Area | Outcome |
| --- | --- |
| Native CPU pipeline | Four strict LLVM levels; debug and release aliases; optional fused matmul. Decisions and invariants in CPU_OPTIMIZATION_SPECIFICATION.md. |
| Hot kernel | A sampled profile of the Phase 17 4×4 harness attributed about 91% of self time to matmul. Phase 18 accumulates four independent columns together, with CPU-guarded AVX2 and baseline paths. |
| Correctness | Differential MNVM checks at four levels, forced fallback tests, numerical oracle, checked overflow and bilingual diagnostics. See TEST_VERIFICATION_REPORT.md. |
| Experiments | One-thread OpenBLAS comparison, GCC profile generation/consumption, full/ThinLTO and a private object-reuse trial. See PGO_LTO_GUIDE.md. |
| Performance gate | Two paired pinned-CPU runs, seven program workloads and a 192 MiB batched ABI traversal. Raw data and statistical scope in PERFORMANCE_COMPARISON.md. |
| Release | Local engineering candidate. Independent host replication, controlled power/temperature, hosted CI and distribution qualification remain open. |

Review with `git diff 81ae333..phase-18-cpu-optimization`. Production changes are localized to mn-cli's build parser, native compiler driver and ABI bridge. Supporting changes touch the native CI job, release inventory, version files, tests, benchmarks and documentation. The verification archive records the exact phase-end SHA and the commands executed on it. To roll back, build 81ae333 from a separate worktree. Existing MNBC images need no migration. PHASE_19_EXECUTION_PLAN.md defines the hardware and numerical evidence required to start CUDA work.
