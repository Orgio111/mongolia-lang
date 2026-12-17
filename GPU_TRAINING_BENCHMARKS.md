# GPU TRAINING BENCHMARKS / GPU сургалтын хэмжилт

**Огноо:** 2026-12-18
**Төлөв:** `NOT_MEASURED_THIS_SESSION` — энэ sessionд native `.mn` GPU сургалтын
гүйцэтгэлийн benchmark **ажиллуулаагүй**. Зөвхөн зөвшил (correctness) шалгасан.

## 1. Энэ sessionд бодитоор хийсэн

- `nano::tests::cuda_full_bptt_matches_cpu` (ignored, `MN_CUDA_WORKER`-той) — **PASS**.
  CudaFull forward/backward нь CPU reference-тэй BF16 хүлцэл дотор нийцэв.
- Windowed truncated BPTT — CPU дээр зөвшил, детерминизм, resume-ийн тэгш байдал.
- Ажиллуулсан команд:
  ```
  MN_CUDA_WORKER=$PWD/tools/cuda/mn-cuda-worker \
    cargo test --workspace --locked -- --include-ignored
  ```
  Үр дүн: бүгд OK, 0 failed; mn-train 101/101.

## 2. Хэмжээгүй (шударга, хийсвэрлэхгүй)

Дараах хэмжилтүүд **хийгдээгүй** тул ямар ч тоо энд бичихгүй:

- CudaFull end-to-end latency, throughput, tokens/sec.
- Host-device transfer bytes, kernel launch count.
- BF16 / FP16 / packed-ternary / LoRA / QLoRA GPU гүйцэтгэл.
- Thermal (температур) ба power (хүч) хэмжилт.
- Nsight Compute / `ncu` counter (суулгагдаагүй).

## 3. Гадаад хэмжилт vs native `.mn` хэмжилт

- Гадаад cuBLAS TFLOPS (FP32/TF32/FP16/BF16) ба OpenVINO-ийн үр дүн нь
  **техник хангамжийн чанарын шалгалт**; `.mn` runtime-ийн хэмжилт **биш**.
- Энэ файл тэдгээрийг native гэж дахин тайлбарлахгүй, хуулбарлахгүй.

## 4. Дахин үүсгэх (ирээдүйд)

Release build-ээр, warm-up + давтан хэмжилттэйгээр:

```
cargo build --release -p mn-train --locked
MN_CUDA_WORKER=$PWD/tools/cuda/mn-cuda-worker \
  ./target/release/mn-train nano-train DATA OUT --size smoke --steps N --backend cuda
```

`/usr/bin/time -v` (peak RSS) болон `nvidia-smi dmon` (VRAM/температур/хүч)-ийг
зэрэг ажиллуулж бүртгэнэ. Үр дүнг гаргасны дараа л энэ файлд тоо нэмнэ.

**Дүгнэлт:** GPU сургалтын гүйцэтгэлийн мэдэгдэл `NOT_MEASURED_THIS_SESSION`.

## Stage P resident smoke qualification (supersedes previous no-measurement note)

Use the release command in tools/cuda/README.md under Stage P, fresh output per run. Linux i5-13420H, RTX 4050 Laptop SM 89, driver 620.85.02, CUDA 13.5, 36,936 parameters, FP32 GRU with BF16-rounded FP32 compute copies, default seed 1, batch one, accumulation two, clip 0.01. data/tiny_test.txt is read whole including newlines: 35 predictions/document × 12 = 420 predicted bytes. No tokenizer. One warm-up, five independent CLI invocations including checkpoint I/O, 224.898/219.733/225.481/231.149/228.034 ms. Median 225.481 ms, 1,862.7 predicted bytes/s, 26.61 updates/s. Linux RUSAGE_CHILDREN max RSS 187784 KiB across the harness (not aggregate RSS). Total GPU peak NOT_MEASURED. Final loss 5.3782773, final preclip norm 0.9794341; CPU and GPU evaluation on data/two_docs.txt both printed 5.5899243.

One run: 444912 H2D bytes (66 copies), 443304 D2H (36 copies), 2418 launches, 212 explicit barriers, peak reserved 1046612 bytes, 275 reuses. Six separately restarted one-step calls with the same knobs and checkpoint continuation: 443512 H2D + 443244 D2H per call. 83.31% lower combined tensor traffic for the one-session run vs that restart baseline, not a speedup claim. Both produced SHA-256 9c12a50baf1e796ab7e78aab91b8d214cf6045222f9655b3b01779f331e3f105. This is a correctness fixture, not language-quality evaluation.

## Stage P mixed forward — RTX 4050 Laptop, i5-13420H, CUDA 13.5

Use scripts/release/stage-p-benchmark.sh per tools/cuda/README.md. Same 36,936-parameter smoke workload as above; separate runs with sampling enabled, one warm-up then five measured wall times including startup and checkpoint I/O. Six identical checkpoint files within each mode. Maxima sampled across warm-up and timed runs, not true peaks or exclusive device usage.

| WMMA forward | CLI ms (5) | median ms | predicted bytes/s | trainer/worker KiB | GPU MiB / utilization / watts / °C |
|---|---|---:|---:|---|---|
| BF16 | 411.464,330.830,306.418,318.817,305.785 | 318.817 | 1317.37 | 5336/187248 | 127 / 32% / 10.78 / 44.96 |
| FP16 | 301.140,286.022,291.784,277.672,280.561 | 286.022 | 1468.42 | 6956/187200 | 127 / 3% / 12.43 / 45.39 |

No speedup claim. Mixed precision changes rounding: forcing mixed modes into the FP32-only replay test failed its 5e-6 CPU loss tolerance. No threshold was relaxed. The mode-specific CLI test compares 2+1 vs 3 updates byte-for-byte and checks evaluation vs pre-update loss. Step 3: FP32 5.484875, BF16 5.484901, FP16 5.4847994. Both mixed runs passed compute-sanitizer memcheck. Offline sm_89 SASS contains HMMA.16816.F32 and HMMA.16816.F32.BF16. Nsight Compute 2026.4.1 returned ERR_NVGPUCTRPERM; utilization counters NOT_MEASURED.
