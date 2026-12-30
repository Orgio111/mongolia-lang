# Local CPU benchmark

Run python3 benchmark.py in experimental/inference. A single client uses a warm, preloaded fixture. Ten warmups precede 100 measured calls per length. The one-token request includes prefill and approximates time to first token for this synchronous interface. Quantiles cover complete calls. Throughput counts generated tokens including prefill time.

~~~
Linux-6.18.57-x86_64-with-glibc2.41 x86_64 3.12.14
1 output token(s), n=100, p50=0.1610 ms, p95=0.2699 ms, aggregate output tokens/s=5469.5
8 output token(s), n=100, p50=0.6030 ms, p95=0.8145 ms, aggregate output tokens/s=12598.4
Linux process max RSS (KiB) 12160
~~~

Observed on a shared x86-64 Linux host. RSS includes Python and allocator overhead. Results describe this fixture only. No matching Phase 23 decoder, energy readings, VRAM or multi-device measurements were available.
