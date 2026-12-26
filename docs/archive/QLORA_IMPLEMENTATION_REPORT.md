# QLoRA IMPLEMENTATION REPORT / QLoRA хэрэгжүүлэлтийн тайлан

**Огноо:** 2026-12-18
**Төлөв:** `EXPERIMENTAL` — зөвхөн Nano-гийн head LoRA + NF4 packing демо; бүрэн QLoRA биш.

---

## 1. Одоо байгаа

- `crates/mn-train/src/head_adapter.rs`: Nano-гийн **frozen next-byte head** дээр LoRA
  (rank 1..16, alpha (0,64], CPU, full-batch SGD). `--nf4 [--double-quant]` сонголттой.
  Held-out scoring, generation нь батлагдсан replay-аар шалгагдана.
- `crates/mn-train/src/adapter.rs`: LoRA/NF4 **демо** (хаалттай, хувилбарлагдсан
  суурь гэр бүл; файлаас уншихгүй).
- `std/ai/adapter.mn`, `std/ai/distill.mn`: .mn талын тодорхойлолт.
- `n26_distill` (6 тест) нь distillation/adapter-ийн CPU зан төлөвийг шалгана.

## 2. Батлагдаагүй / дутуу

- Бүрэн QLoRA: blockwise 4-bit суурь жингийн **бодит** хадгалалт ба dequantize-ийн
  execution (NF4 демо нь жижиг хаалттай гэр бүлд л).
- Олон target layer (q/k/v/o, MLP) дээр LoRA; одоо зөвхөн head.
- Frozen base invariance-ийг бүрэн загвар дээр батлах.
- GPU-resident adapter execution.
- Adapter merge/compose, double quantization-ийн бодит ашиг.
- Full fine-tune-тэй ижил жижиг ажиллагаанд харьцуулах.

## 3. Дүгнэлт

Head-only LoRA-г QLoRA гэж ангилахгүй. Бүрэн QLoRA `NOT_IMPLEMENTED`.
