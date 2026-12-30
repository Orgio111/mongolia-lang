# TERNARY GPU REPORT / Гурван утгат (ternary) GPU тайлан

**Огноо:** 2026-12-18
**Төлөв:** `NOT_IMPLEMENTED` (GPU packed-ternary compute)

---

## 1. Одоогийн байдал

- `mn_core::simd` нь ternary **CPU** үйлдлүүдтэй: `pack_ternary`, `unpack_ternary`,
  `quantize_ternary_packed/grouped`, `dot_ternary`, `matvec_ternary`,
  `matvec_ternary_grouped`, `ternary_stats`.
- Эдгээр нь **scalar** гүйцэтгэлтэй (`ternary_dot_at` нь индексээр давтана).
  AVX2/AVX-VNNI ternary kernel байхгүй.
- `n25_bitlinear` (5 тест) нь CPU дээрх ternary QAT/bitlinear-ийг шалгана.
- `std/ai/bitlm.mn` ба `crates/mn-train/src/bitlm.rs` нь ternary-packed causal byte
  хэлний загварыг CPU дээр ажиллуулна.
- CUDA worker (`tools/cuda/strict_f64.cu`, `worker.cpp`) нь F64/BF16/FP16 GEMM,
  transpose, AdamW, VJP зэргийг дэмждэг ч **ternary packed matmul kernel байхгүй**.

## 2. Юу батлагдаагүй

- GPU дээрх packed 2-bit ternary matmul-ийн гүйцэтгэл, хурд.
- Integer accumulation-ийн математик зөв байдал GPU дээр.
- AVX-VNNI INT8-ийг ternary-д ашиглах (INT8 болон ternary ижил биш).
- 1.58-bit Tensor Core арифметик (Ada Lovelace-д ийм тусгай заавар байхгүй).

**Чухал:** 2-bit хадгалалт нь 2-bit compute гэсэн үг биш. Packed хадгалалт нь
санах ой хэмнэдэг ч, одоогийн CPU зам нь задлаад f32-оор тооцдог тул хурдны
баталгаа байхгүй.

## 3. Дараагийн алхам (хэрэв хийх бол)

1. `strict_f64.cu`-д `mn19_ternary_gemv` kernel (2-bit код тайлж, бүлгийн scale-аар
   f32 хуримтлуулах).
2. `worker.cpp`-д шинэ resident op + u8 packed/scale дамжуулах зам.
3. `ResidentSession`-д Rust API, CPU/GPU паритет тест (tolerance-той).
4. `pack_ternary`-ийн кодчилолтой яг таарахыг тестээр батлах.

Энэ ажил хийгдээгүй тул `NOT_IMPLEMENTED` гэж бүртгэв.
