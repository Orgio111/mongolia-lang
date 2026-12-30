# Qualification measurements

| Python fixture on local x86-64 Linux | Phase 24 p50 / p95 ms | Phase 25 p50 / p95 ms |
|---|---:|---:|
| One token, including prefill | 0.1610 / 0.2699 | 0.1572 / 0.2453 |
| Eight tokens | 0.6030 / 0.8145 | 0.5774 / 0.7665 |

Input and methodology are pinned to c002a11 and LLM_BENCHMARK_REPORT.md. The runs use a shared host, ten warmups, then 100 requests per output length. RSS reached 12160 KiB. These observations have no paired confidence interval and cannot establish a performance change. Compiler throughput qualification still requires clean paired builds. The existing PR gate reviews a lexer, parser or matmul32 regression above 20% in at least five of six paired batches. Retain raw pairs with the commit, target, compiler, flags and hardware before approving the comparison.
