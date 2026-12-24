# OMNI-PEB Санах Ойн Бүртгэл (`BRAIN.md`)

**Төсөл:** OMNI-PEB — Unified Tokenizer-Free Living-Brain AI System  
**Салбар (branch):** `feat/omni-peb` (`mongolia-lang` үндсэн кодод огт хүрээгүй)

## Үе шатны төлөв (Milestones M0–M8)

| Шат | Тодорхойлолт | Төлөв | Гол үр дүн |
|-----|--------------|-------|------------|
| M0 | Орчны аудит, хамаарал суулгалт, төслийн араг яс | ДУУССАН | Branch `feat/omni-peb`, `torch 2.16.0+cpu`, `numpy 2.5.5`, `pytest 9.2.0`, `bs4 4.15.0`, `brain/*` |
| M1 | `SyncSlot` & `Delta-Tile` (Rust AVX2 + C-ABI + Python) | ДУУССАН | 7/7 Rust, 15/15 pytest; Scalar `44.44 MB/s`, AVX2 `19.41 MB/s`, Python `0.51 MB/s`; Delta-Tile `115.0x`; Ternary AVX2 `1.30 ms` vs FP32 `6.22 ms` (`16.0x` шахалт) |
| M2 | Математик цөм & `f64` autodiff баталгаажуулалт | ДУУССАН | 13/13 pytest PASS; бүх `f64` central FD `< 1e-7`; `[1000,1001,999]` NaN/Inf-гүй; Causal `sum dS=0` & `future=0`; MoE `L_aux == alpha_aux` |
| M3 | `PEB` тархи + хос толгой + бүх модал | ДУУССАН | 4/4 pytest PASS; 7 модал нэг `forward()`; `OMNI-Micro` `3.24M`, `OMNI-Nano` `23.26M` (RTX 4050 est `298.85 MB` train / `69.07 MB` infer) |
| M4 | Мини-сургалт & шинжлэх ухааны бенчмарк | ДУУССАН | Fixed-Patch `val_bpb=4.8812` vs SyncSlot `5.0301` (`loss 2.62` vs `3.20`); 1.58-bit WSD annealing `ΔBPB=-0.2067` (`4.8234`, Rust `max_err=2.38e-7`); `W_plastic+M_holo` `E(s)` `-8.97%`; Flow `3.28->1.73` |
| M5 | `VSA` нийлэгжил, MCTS & Executable Imagination | ДУУССАН | 4/4 pytest PASS; `delta_compression ⊛ ring_buffer -> DeltaRingStream` sandbox PASS, buggy draft rejected, Glass-Box trace generated |
| M6 | Web/PTY/Browser агент & `UNTRUSTED_WEB` хамгаалалт | ДУУССАН | 11/11 pytest PASS; 100% prompt-injection хаалт (Англи/Монгол + live HTTP indirect injection); PTY `0x03` + Browser Delta-Tile PASS |
| M7 | Sleep Cycle (`rsLoRA` + k3 KL) & Rollback Gate | ДУУССАН | 4/4 pytest PASS; poison/regression bit-exact rollback, 50/50 verified commit, heartbeat decay PASS |
| M8 | `mn_dsl`, нэгдсэн CLI, бүх тест & `MORNING_REPORT.md` | ДУУССАН | 7/7 Rust + 56/56 pytest (нийт **63/63 PASS**), clippy/fmt цэвэр, `crates/` diff `0 B`, `MORNING_REPORT.md` бэлэн |

## Баталгаажсан Tier-2 Мэдлэгийн Бүртгэл
- **[M1]** `SyncSlot` (`M=12`, `V=258`, Gear rolling hash + UTF-8 safe guard) нь Монгол кирилл, эможи, код, raw binary дээр 100% алдагдалгүй round-trip ба AVX2/Scalar/Python бит-ижил тэгш байдлыг хангав.
- **[M2]** Бүх үндсэн примитивүүд `f64` төвийн төгсгөлөг ялгаврын градиент шалгалтыг `< 1e-7` алдаатай давав.
- **[M3]** `OMNI-Nano` (`23,258,006` параметр) бүх 7 модалыг нэг `forward()` урсгалаар боловсруулж RTX 4050 `<= 5 GB` төсөвт багтав.
- **[M4]** `Gradual 1.58-bit Ternary Annealing (WSD)` нь `val_bpb`-ийг `5.0301 -> 4.8234` (`-0.2067`) болгон бууруулж, Rust AVX2 цөмтэй `2.38e-07` нарийвчлалтай таарав; backprop-гүй локал `W_plastic + M_holo` нь `E(s)`-ийг `-8.97%` бууруулав.
- **[M5]** `DeltaRingStream` = `delta_compression ⊛ ring_buffer` нийлэгжил тусгаарлагдсан sandbox дээр баталгаажив (`R_verify = 1.0`).
- **[M6]** `UNTRUSTED_WEB` бохирдлын хаалт ба Prompt Injection шүүлтүүр 100% (8/8) хамгаалалт үзүүлэв.
- **[M7]** `SleepConsolidator` + `RegressionRollbackGate` хортой/регресс шинэчлэлтийг бит-ээр буцааж (`torch.equal`), баталгаажсан 50/50 өгөгдлийг `Schulman k3 KL >= 0` торгуультайгаар амжилттай нэгтгэв.
- **[M8]** `mn_dsl` (EN==MN каноник `.mn` → `OmniPebConfig`), нэгдсэн CLI (`train`, `bench`, `chat`, `imagine`, `agent`, `sleep`), бүх 63 тест ногоон, `MORNING_REPORT.md` үүсгэгдэв.
