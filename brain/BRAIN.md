# OMNI-PEB Санах Ойн Бүртгэл (`BRAIN.md`)

**Төсөл:** OMNI-PEB — Unified Tokenizer-Free Living-Brain AI System  
**Салбар (branch):** `feat/omni-peb` (`mongolia-lang` үндсэн кодод огт хүрээгүй)

## Үе шатны төлөв (Milestones M0–M8)

| Шат | Тодорхойлолт | Төлөв | Гол үр дүн |
|-----|--------------|-------|------------|
| M0 | Орчны аудит, хамаарал суулгалт, төслийн араг яс | ДУУССАН | Branch `feat/omni-peb`, `torch 2.16.0+cpu`, `numpy 2.5.5`, `pytest 9.2.0`, `bs4 4.15.0`, `brain/*` |
| M1 | `SyncSlot` & `Delta-Tile` (Rust AVX2 + C-ABI + Python) | ДУУССАН | 7/7 Rust, 15/15 pytest, clippy/fmt цэвэр; Scalar `44.44 MB/s`, AVX2 `19.41 MB/s`, Python `0.51 MB/s`; Delta-Tile `115.0x`; Ternary AVX2 `1.30 ms` vs FP32 `6.22 ms` (`16.0x` шахалт, `max_err=6.85e-7`) |
| M2 | Математик цөм & `f64` autodiff баталгаажуулалт | ДУУССАН | 13/13 pytest PASS; бүх `f64` central FD `< 1e-7`; `[1000,1001,999]` NaN/Inf-гүй; Causal `sum dS=0` & `future=0`; MoE `L_aux == alpha_aux` |
| M3 | `PEB` тархи + хос толгой + бүх модал | ДУУССАН | 4/4 pytest PASS; бүх 7 модал нэг `forward()`; PEB энерги бууралт + backprop-гүй `W_plastic`/`M_holo`; `OMNI-Micro` `3.24M`, `OMNI-Nano` `23.26M` (RTX 4050 est `298.85 MB` train / `69.07 MB` infer, KV `11.64x` бага) |
| M4 | Мини-сургалт & шинжлэх ухааны бенчмарк | ЯВАГДАЖ БАЙНА | — |
| M5 | `VSA` нийлэгжил, MCTS & Executable Imagination | ХҮЛЭЭГДЭЖ БАЙНА | — |
| M6 | Web/PTY/Browser агент & `UNTRUSTED_WEB` хамгаалалт | ХҮЛЭЭГДЭЖ БАЙНА | — |
| M7 | Sleep Cycle (`rsLoRA` + k3 KL) & Rollback Gate | ХҮЛЭЭГДЭЖ БАЙНА | — |
| M8 | `mn_dsl`, нэгдсэн CLI, бүх тест & `MORNING_REPORT.md` | ХҮЛЭЭГДЭЖ БАЙНА | — |

## Баталгаажсан Tier-2 Мэдлэгийн Бүртгэл
- **[M1]** `SyncSlot` (`M=12`, `V=258`, Gear rolling hash + UTF-8 safe guard) нь Монгол кирилл, эможи, код, raw binary дээр 100% алдагдалгүй round-trip ба AVX2/Scalar/Python бит-ижил тэгш байдлыг хангав.
- **[M2]** Бүх үндсэн примитивүүд (`RMSNorm`, `SwiGLU`, `RoPE3D`, `GQA`, `CrossEntropy`, `rsLoRA`) `f64` төвийн төгсгөлөг ялгаврын градиент шалгалтыг `< 1e-7` алдаатай давав.
- **[M3]** `OMNI-Nano` (`23,258,006` параметр, 60.41% 1.58-bit backbone) болон `OMNI-Micro` (`3,242,806` параметр) нь текст, код, аудио, зураг, видео 3D tubelet, Delta-Tile, binary action, `UNTRUSTED_WEB` бүгдийг нэг `forward()` урсгалаар алдаагүй боловсруулав.
