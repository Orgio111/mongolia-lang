# LOW-VRAM TRAINING ENGINE REPORT / Бага VRAM-тай сургалтын орчин

**Огноо:** 2026-12-18
**Төлөв:** `IMPLEMENTED_PARTIAL` — санах ойн элсэлт + gradient accumulation бодитоор ажиллана;
бусад боломжууд төлөвлөгдөнө, гүйцэтгэгдээгүй.

Зорилтот төхөөрөмж: RTX 4050 Laptop, ~6 GiB VRAM, 16 GiB RAM.

---

## 1. Бодитоор ажиллаж буй

### 1.1 Host memory admission (`crates/mn-train/src/budget.rs`)
`nano-train`/`nano-resume`/`nano-eval` нь `budget::admit`-аар оролтын хамгийн урт
документ болон peak-ийг тооцож, host-ийн боломжтой санах ойн 3/4-өөс хэтрэхгүй бол
эхлэхгүй. `--budget-mib`-ээр дээд хязгаар тавина. Энэ нь бодит гүйцэтгэлд хэрэгжинэ.

### 1.2 Gradient accumulation + global-norm clipping (`nano::train_accum_on`)
`--accum N` нь optimizer step бүрд `N` документын градиентийг хуримтлуулж дунджалж,
дараа нь нэг AdamW алхам хийнэ. `--clip R` нь глобал L2 нормыг `R`-ээр хязгаарлана.
AdamW-ийн өмнө `NaN/Inf` градиентийг илрүүлж алдаа буцаана (чимээгүй үргэлжлүүлэхгүй).

- `accum == 1`, `clip == 0` нь `train_on`-той **байт-ижил** MNMF үүсгэдэг (тестээр батлагдсан).
- Determinism: ижил seed/аргументтай хоёр ажиллагаа ижил sha256 чекпойнт үүсгэв:
  `13082d0f480931ace9cdefb94e6492f9b7345cf1625e3ad9212270c6002ecc0b`.
- `--accum 0` → exit 2, файл бичихгүй.

### 1.3 VRAM төсөв (planner)
`mn-train plan` нь жин/master/градиент/AdamW/активацийг checked `u128`-ээр тооцож,
үнэгүй VRAM-д багтах micro-batch, accumulation, checkpointing-ийг сонгоно. Багтахгүй бол
шаардлагатай MiB-тэй тодорхой алдаа. Дэлгэрэнгүй: `ADAPTIVE_SCHEDULER_REPORT.md`.

## 2. Төлөвлөгддөг ч гүйцэтгэгдээгүй (шударга)

Дараах боломжууд planner-т **загварчлагдсан** боловч бодит execution loop-д холбогдоогүй:

- Multi-sequence micro-batch (нэг алхамд олон дараалал). Одоогийн accumulation нь
  нэг документ/микро-алхам.
- Activation checkpointing / selective recomputation-ийн бодит гүйцэтгэл (зөвхөн
  санах ойн тооцоонд нөлөөлнө).
- CPU optimizer offload-ийн бодит гүйцэтгэл.
- Pinned host memory, асинхрон transfer-ийн шинэ зам (CUDA head GEMM-ийн одоо байгаа
  зам хэвээр).
- Динамик batch-size-ийг хэмжсэн latency/OOM-д үндэслэн тохируулах.
- Recoverable OOM-ийн бодит туршилт (planner нь урьдчилан сэргийлнэ; runtime OOM
  сэргээлт хийгдээгүй).

## 3. Тестийн нотолгоо

```
cargo test -p mn-train --locked -- accumulation
# 4 passed (3 nano accumulation + 1 scheduler micro-batch)

cargo run -q -p mn-train -- nano-train data/two_docs.txt OUT.mn \
  --size tiny --steps 6 --seed 1 --accum 2 --clip 1.0
# step=6 loss=5.5787354 params=3102
```

## 4. Дүгнэлт

Бага VRAM-ийн **элсэлт ба градиент хуримтлал** бодитоор ажиллана. Бүрэн 6GB
low-VRAM engine (multi-sequence microbatch, activation checkpointing execution,
CPU offload execution, adaptive OOM recovery) хараахан `NOT_IMPLEMENTED`.

---

## 5. 2026-12-18 шинэчлэл — цонхт (windowed) truncated BPTT

`nano::train_windows_on` нь баримт бүрийг `window` токены цонх болгон хувааж, GRU
далд төлөвийг цонхны хооронд зөөж (stateful), баримтын хил дээр тэглэнэ. Арын
тархалт цонхны хил дээр таслагдана (truncated BPTT), тиймээс идэвхжлийн санах ой
нь бүхэл баримтын оронд **нэг цонхоор** хязгаарлагдана. Цонхны градиентийг
`window_tokens / document_tokens`-оор жинлэснээр нийлбэр нь баримтын дундаж
градиент болно.

- `window` нь бүх баримтын уртаас их буюу тэнцүү үед нэг цонх үүсч, үр дүн нь
  `train_on`/`train_accum_on`-той **байт-ижил** (тестээр батлагдсан).
- Жижиг цонхтой сургалт тогтвортой, детерминит; бүрэн BPTT-ээс ялгаатай (таслалт).
- Checkpoint нь баримтын хил дээр хадгалагдах тул resume нь тасралтгүй сургалттай
  ижил MNMF үүсгэдэг.
- CLI: `--window N` (0 = унтраалт, >=2 = асаалт). `--window 1` → exit 2.
- CudaFull backend дээр цонхт BPTT **дэмжигдэхгүй** (тодорхой алдаа, чимээгүй CPU
  fallback байхгүй), учир нь түүний per-token forward нь `h0` хүлээж авахгүй.
- Тест: `cargo test -p mn-train --locked -- windowed` → **5 passed**.

Дараах нь хараахан `NOT_IMPLEMENTED`: олон дараалалт micro-batch, activation
checkpointing/recompute-ийн бодит гүйцэтгэл, CPU optimizer offload, adaptive OOM
сэргээлт.
