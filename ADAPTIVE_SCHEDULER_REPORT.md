# ADAPTIVE HARDWARE SCHEDULER REPORT / Адаптив техник хангамжийн хуваарьлагч

**Огноо:** 2026-12-18
**Код:** `crates/mn-train/src/scheduler.rs`
**CLI:** `mn-train plan PROFILE ...`, `mn-train qualify ...`
**Төлөв:** `COMPLETED_VERIFIED` (төлөвлөлт/элсэлтийн түвшинд; бодит сургалт гүйцэтгэдэггүй)

---

## 1. Юу хийгдсэн

`mn-train` дотор шинэ `scheduler` модуль нэмэгдсэн. Энэ нь:

- `mn_core::hardware::detect()`-ээр **бодит** CPU feature (AVX2/FMA/AVX-VNNI) ба `nvidia-smi` GPU
  мэдээллийг уншина. Байхгүй төхөөрөмжийг зохиомлоор таамаглахгүй.
- `u128` checked арифметикаар параметр/градиент/оптимизатор/активацийн санах ойг тооцно.
- **CPU эсвэл GPU**, **precision (fp32/bf16/fp16/ternary)**, **micro-batch**,
  **gradient accumulation**, **activation checkpointing**-ийг сонгож, шийдвэрийн шалтгааныг
  тодорхой бичнэ.
- Хүссэн backend боломжгүй бол **шууд алдаа** буцаана. Чимээгүй CPU fallback хийхгүй.

## 2. Санах ойн тооцооны загвар

Параметр бүрийн байт (сургалт, AdamW):

| precision | жин | master | градиент | AdamW m+v | нийт/парам |
|---|---:|---:|---:|---:|---:|
| fp32 | 4 | 0 | 4 | 8 | 16 |
| bf16 / fp16 | 2 | 4 | 4 | 8 | 18 |
| ternary (2-bit + scale) | ~0.28 | 4 | 4 | 8 | ~16.28 |

Тэмдэглэл: ternary нь **зөвхөн хадгалалтын** хэмнэлт. Энэ нь packed compute эсвэл
хурдны баталгаа биш (доор `TERNARY_GPU_REPORT.md`).

Активацийн санах ой нь `nano.rs`-ийн FP32 cache-тай нийцнэ:
`8*(emb + 5*hid + VOCAB) + 512` байт/токен. Checkpointing үед 64-токений сегментээр
хадгалж, нэг цонхыг ажлын санах ой болгоно (загварын тооцоо, бодит recompute биш).

## 3. Шийдвэрийн дүрэм

- `--backend auto`: GPU байгаа ба статик төлөв үнэгүй VRAM-д багтвал GPU (Ada/sm_89 → BF16);
  багтахгүй бол CPU (FP32) руу **тайлбартай** шилжинэ.
- `--backend gpu`: GPU байхгүй эсвэл статик төлөв багтахгүй бол **алдаа**. Fallback байхгүй.
- `--backend cpu`: CPU бюджет (host-ийн 3/4). Precision нь CPU-д FP32 (GPU-ийн BF16-г
  чимээгүй өвлөхгүй).
- `--precision` тодорхой өгвөл түүнийг хүндэтгэнэ.
- Micro-batch нь `batch_tokens`-ыг бүрэн хамрах хамгийн том утга; үлдсэнийг
  gradient accumulation-аар нөхнө. Багтахгүй бол checkpointing туршина; тэгсэн ч
  багтахгүй бол шаардлагатай MiB-тэй алдаа.

## 4. Бодит гүйцэтгэлийн жишээ (RTX 4050 Laptop, 5785 MiB free)

```
$ mn-train plan nano
{"profile":"nano","parameters":11556360,"precision":"bf16","backend":"gpu",
 "micro_batch":4,"accumulation":1,"peak_mib":561, ...}
```

```
$ mn-train plan nano --backend cpu
{"profile":"nano","precision":"fp32","backend":"cpu","peak_mib":539, ...}
```

```
$ mn-train plan 1b --backend gpu
GPU backend requested but static state 17167 MiB + reserve exceeds budget 5785 MiB
(free VRAM 5785 MiB); reduce parameters/precision or request --backend cpu
```

`--tflops` өгсөн үед л `est_seconds_per_step` гарна. Жишээ нь 300m-д `--tflops 6.8`
нь гадаад cuBLAS хэмжилтээс авсан **таамаг** бөгөөд `.mn` runtime-ийн хэмжилт биш.

## 5. Прогрессив элсэлтийн дүн (`mn-train qualify`)

Sequence=1024, batch_tokens=4096, auto precision:

| Target | Feasible | Backend | Precision | Peak MiB | micro | accum |
|---|---|---:|---|---:|---:|---:|
| 36.9k | тийм | gpu | bf16 | 86 | 4 | 1 |
| 100k | тийм | gpu | bf16 | 111 | 4 | 1 |
| 500k | тийм | gpu | bf16 | 160 | 4 | 1 |
| 1m | тийм | gpu | bf16 | 200 | 4 | 1 |
| 3m | тийм | gpu | bf16 | 314 | 4 | 1 |
| 11.6m | тийм | gpu | bf16 | 561 | 4 | 1 |
| 50m | тийм | gpu | bf16 | 1699 | 4 | 1 |
| 100m | тийм | gpu | bf16 | 2874 | 4 | 1 |
| 300m | тийм | gpu | bf16 | 5686 | 1 | 4 |
| 1b | **үгүй** | – | – | – | – | – |

1b-ийн алдаа: `static state 15259 MiB + reserve exceeds cpu budget 3621 MiB`.
Энэ нь зөвхөн **санах ойн элсэлт**. Convergence, thermal, throughput-ийг батлаагүй.

## 6. Тестийн нотолгоо

```
cargo test -p mn-train --locked -- scheduler
# 15 passed; 0 failed
```

Хамрах хүрээ: integer sqrt, нарийн параметрийн тоо, fp32/bf16 static, ternary storage,
GPU байхгүй үед алдаа, GPU багтахгүй үед fallback хийхгүй байх, auto→CPU тайлбар,
micro-batch/accumulation хамрах, 1b infeasible, checkpointing идэвхжих, duration зөвхөн
`--tflops`-тай, буруу хүсэлтүүд, qualify target эрэмбэ.

## 7. Хязгаарлалт (шударга)

- Энэ нь **төлөвлөлт**. `plan`/`qualify` нь сургалт гүйцэтгэхгүй.
- Nominal (>11.6m) профильд активацийн загвар нь нэг давхаргын өргөний прокси; бодит
  архитектур биш.
- Нэг optimizer step-д олон **дараалал** (multi-sequence) гүйцэтгэдэг цикл хараахан
  холбогдоогүй; одоогийн `--accum` нь нэг документ/микро-алхам (Stage N).
- Activation checkpointing нь зөвхөн төлөвлөгдөнө; бодит recompute гүйцэтгэл хийгдээгүй.
- Thermal/power/occupancy мэдрэгч, хэмжсэн latency-д суурилсан динамик шийдвэр хийгдээгүй.
