# Allocation admission

MN_CUDA_BUDGET_BYTES optionally sets a decimal unsigned per-worker cap on requested
tensor payload bytes. Zero denies all allocations. The default is 24,000,000 bytes
(three maximum-sized f64 arrays). Reject malformed limits and reject oversized
requests before driver initialization. Count input and output simultaneously.
Context overhead and driver-owned memory are outside this payload budget.
A driver allocation failure propagates as E_CUDA. A fresh invocation starts with a
new context. There is no pool or retry on an already failing context.

Acceptance tests: a 2×2 f64 product needs exactly 96 bytes. With 95 bytes it
must fail before driver initialization. With 96 bytes it must match the CPU result.
