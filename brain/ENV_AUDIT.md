# OMNI-PEB Орчны Аудит (`ENV_AUDIT.md`)

**Огноо:** 2026-12-23 (UTC)  
**Төслийн зам:** `/home/antigravity/Orgio111/mongolia-lang`  
**Git салбар:** `feat/omni-peb` (эх `main` @ `4e4d2f7`)

## Техник хангамж (Бодит хэмжилт)
- **GPU (`nvidia-smi`):** Байхгүй (`nvidia-smi: command not found`, `torch.cuda.is_available() == False`)
- **CPU:** `4× Intel(R) Xeon(R) CPU @ 2.00GHz` (NUMA node 0, cores 0–3)
- **SIMD өргөтгөлүүд:** `avx`, `avx2`, `fma`, `f16c`, `sse4_1`, `sse4_2`, `avx512f`, `avx512dq`, `avx512cd`, `avx512bw`, `avx512vl`
- **RAM:** `15 GiB` нийт (`~15 GiB` боломжтой), `8.0 GiB` swap
- **Диск:** `98 GiB` нийт, `85 GiB` сул

## Програм хангамжийн орчин
- **OS:** Linux (Ubuntu 24.04 x86_64)
- **Rust:** `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0 (3acc79c0c 2026-11-05)` (`rustfmt`, `clippy` суусан)
- **C/C++:** `/usr/bin/gcc`, `/usr/bin/g++`
- **Python:** `Python 3.12.16` (`/opt/pyenv/shims/python3`)
- **PyTorch & Сангууд:**
  - `torch 2.16.0+cpu` (`cuda: False`)
  - `numpy 2.5.5`
  - `pytest 9.2.0`
  - `beautifulsoup4 4.15.0`
  - Өмнө суусан: `pillow 13.0.0`, `fastapi 0.163.2`, `uvicorn 0.54.0`

## Тайлбар
GPU байхгүй тул бүх сургалт, бенчмарк, тестийг CPU (`float32`) дээр бодитоор гүйцэтгэж, PyTorch кодыг `cuda` + `bfloat16` автоматаар идэвхжих байдлаар бичив. Нэмэлтээр зорилтот **RTX 4050 (`<= 5 GB VRAM`)** дээрх `OMNI-Nano` (~18M–22M параметр) санах ойн аналитик аудитыг тооцоолсон.
