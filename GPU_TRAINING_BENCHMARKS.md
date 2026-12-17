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
