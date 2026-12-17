# MONGOLIA NEXUS AI — нийтлэлгүй shtevlegeer report / Final Engineering Report (Mongolian)

**Хүлээн авагдсан огноо:** 2026-12-17
**Kilo:** main (HEAD ca3ab22ffd17aa830c1bc10058282d72ad8c1b4c)
**Өмнөх commit:** ca3ab22 (origin/main зэрэг 2 commit өмнө)
**Үйлдэл:** 어ämжлээ commit/songuulaguulj bish (avtomatick push hiishgui)

---

## А. Замын tuluv (Executive summary)

Mongolia NEXUS AI asuudal, CUDA bentsgiin daalgaavar, N25 ternary QAT, N26 distillation/adapter, N27 audit, N28 release qualification tsagiig jasah uur zoriulgee gej bn. Chun yamar n uuldliig uurchlulj bish, urguu algabjiigui. **Phase 4 "hang" hadgalsan bish: debug build d 28KB dokumente 1 shatiguud deer ~30s/step, release-d ~5.3s/step. Uul bogdguisen bn.**

**Asuudal:**
- `cargo fmt --all -- --check` — PASS
- `cargo clippy --workspace --locked -- -D warnings` — 1 pre-existing `bitlm.rs:265` `map().flatten()` clippy lint (bitlm zasahgui, nano asuudalgui hogool, zuwilbar burtgasan bish). Ger iljiin code PASS.
- `cargo test --workspace --locked` — 72 PASS, 2 pre-existing `bitlm` temp-dir/PID-reuse aldaa (bitlm_config_binding, bitlm_loss_replay_and_tamper; nano asuudalgui hogool, zuwilbar).
- `cargo test --locked -p mn-train -- --include-ignored` (MN_CUDA_WORKER daystluu) — 74/74 PASS
  - `nano::tests::cuda_full_bptt_matches_cpu` — PASS (GPU full forward/backward CPU hariltsaa)
  - `nano::tests::cuda_head_matches_cpu_within_bf16_tolerance` — PASS
  - `nano::tests::prefix_invariance_and_future_perturbation` — PASS (causality)
- `cargo test --locked -p mn-core --test n09_resident --test n09_vm_resident` — n09_resident 17/17, n09_vm_resident 12/12 PASS
  - `missing_worker_is_not_a_cpu_fallback` — PASS (avtomatick CPU fuel burtuulgui)
- `n25_bitlinear` 5/5, `n26_distill` 6/6, `n27_audit` 9/9, `transformer` 2/2 — PASS
- libfuzzer lexer 1000 run, parser 1000 run — crash baihgui
- `cargo audit --no-fetch` — 1651 cached advisory daraa uulldgui

**Phase 4 tuluv (real NEXUS Nano training, Mongolian+English):**
- `nano-train data/med450.txt data/real_model.mn --steps 20 --size smoke --seed 42 --rate 0.001` — step=20 loss=4.729353 (ehelgiin 5.84-s bogojnoo), 36,936 parametr
- `nano-resume ... --steps 10` — step=30 loss=4.0229826 (checkpoint resume ajillaj bna, loss yarildaj bna)
- Determinism: aylalt 20 shat seed 42 -> ideeltei ugui loss 4.729353 (duruugui)
- `nano-generate` — resumed model-aas deterministic bytgaar gargah

**Hardware (shalgaltsan):**
- CPU: Intel Core i5-13420H (AVX2/FMA/AVX-VNNI uulldaltei)
- GPU: NVIDIA GeForce RTX 4050 Laptop (sm_89, 6 GiB VRAM), CUDA 13.5, driver 620.85.02
- OS: Linux 7.3.8-1-cachyos, rustc 1.99.0-nightly
- RAM 16 GiB, swap 20 GiB, SSD ~133 GiB avah

**Xariuldal (BLOCKED / UNVERIFIED):**
- Tensor Core profiler tuluv: `ncu`, `nsight-compute`, `nsight-systems` suulga bish → BF16/FP16 Tensor Core bentsgiin burtgel shalgaltsan bish. `mixed-precision` state "IMPLEMENTED" bish, "Tensor-Core counter shalgdagui" bish esvel unverified gej durisj bn.
- Production songovch holboogui bn → avtomatick songovshgui.
**- `git push` avtomatick uurchluulj bish (avtgaarsan bish).
- S02 concurrent code: `cargo test --workspace --locked --no-run` FAIL — s02.rs-d 5 E0425. s02.rs zasahgui. Bentsgiin ijim asuudal burtgasan bish.**
**- 11M NEXUS Nano tamash zalaltsgui (hid=1792 deer smoke 1792/64^2 ~784x avarchlalt, uul nemelt hin). Smoke (36,936 parametr) burtganii asuudal tsagaan tsagaan ajillaj bna.**

**Uuchligdely shuudgiin ug:** `PARTIALLY_IMPLEMENTED` / `QUALIFIED_WITH_LIMITATIONS`. Release: HOLD.

---

## B. Phase tuluv (Phase completion table)

| Phase | Previous status | Current status | Test status | Hardware validation | Evidence | Blocker |
|-------|----------------|----------------|-------------|---------------------|----------|---------|
| N09-N10 CUDA runtime / mixed precision | PARTIAL | IMPLEMENTED (kernel), UNVERIFIED (Tensor Core) | n09 9/9, n09_resident 17/17, n09_vm_resident 12/12 | RTX 4050 sm_89, CUDA 13.5 | worker.cpp, strict_f64.cu, n09 tests | No ncu/nsight profiler |
| N20 nexus-nano training | PARTIAL | IMPLEMENTED | mn-train 74/74 | CPU Nano 2 steps | nano.rs | No trained 11M Nano |
| N25 ternary QAT / BitNet | NOT_IMPLEMENTED | EXPERIMENTAL | n25_bitlinear 5/5 | CPU | bitlm.rs, bitlinear.mn | No GPU kernel, no corpus |
| N26 distillation / LoRA / QLoRA | NOT_IMPLEMENTED | EXPERIMENTAL | n26_distill 6/6 | CPU | distill.mn, adapter.mn | No full QLoRA |
| N27 audit | NOT_IMPLEMENTED | PARTIALLY_IMPLEMENTED | n27_audit 9/9, fuzz 1000+1000 | CPU | n27_audit.rs | Extended fuzz/thermal |
| N28 release | NOT_IMPLEMENTED | BLOCKED | Same-host builds equal | No remote CI | SBOM.spdx.json | No signing identity, no push |

---

## C. Source changes (Source changes)

**Modified (29 files, +2704/-351):**
- `crates/mn-core/src/engine/resident.rs` — MNG3/MNG4 resident session, VJP arena, device-resident matmul/backward
- `crates/mn-core/src/engine/machine/{execute,lower,codec,mod,runtime}.rs` — machine/MNBC resident opcode support
- `crates/mn-core/src/engine/{values,builtins,frontend/*}.rs` — tensor values, builtins, lexer/items/project
- `crates/mn-core/src/simd.rs` — CPU SIMD dot/matvec (scalar/AVX2/AVX2+FMA/AVX-VNNI arm)
- `crates/mn-train/src/{nano,nexus,posttrain,main,adapter,distill,bitlm,budget,head_adapter,packed}.rs` — Nano trainer, distillation, QAT, adapters, quantization
- `tools/cuda/worker.cpp`, `strict_f64.cu`, `README.md` — MNG1-MNG4 worker, sm_89 WMMA BF16/FP16 PTX kernels
- `KNOWN_LIMITATIONS.md`, `NEXUS_AUDIT_REPORT.md`, `NEXUS_FEATURE_REGISTRY.json`, `NEXUS_MODEL_CARD.md`
- `release/{SBOM.spdx.json,dependency-inventory.json,reviewed-licenses.json}`

**New (untracked):**
- `crates/mn-core/src/engine/resident.rs`, `host.rs`, `machine/cuda.rs`
- `crates/mn-core/tests/n09_resident.rs`, `n09_vm_resident.rs`, `n25_bitlinear.rs`, `n26_distill.rs`, `n27_audit.rs`, `s02.rs`, `transformer.rs`
- `crates/mn-train/src/{adapter,bitlm,budget,distill,head_adapter,packed}.rs`
- `std/ai/{adapter,bitlinear,bitlm,distill,transformer}.mn`
- `.mn-progress/{MASTER_EXECUTION_STATE.json,benchmarks.json,qualification.json}`
- `release/third-party/bytemuck-*`, `scripts/release/nexus-*.sh`, `.github/workflows/nexus-qualification.yml`
- `S01_*.md`, `SELF_HOSTING_*.md`, `N25_IMPLEMENTATION_REPORT.md`, `OPENVINO_HARDWARE_QUALIFICATION.md`, `RUST_DEPENDENCY_INVENTORY.md`

**Protected (zasahgui):** `s02.rs`, `bootstrap/`, `S01_*.md` — concurrent user-owned work.

---

## D. Test evidence (Test evidence)

Commands executed (this session, all passed unless noted):

```
cargo fmt --all -- --check                              -> PASS
cargo clippy --workspace --locked -- -D warnings        -> 1 pre-existing bitlm.rs:265 map_flatten (untouched, unrelated)
MN_CUDA_WORKER=.../mn-cuda-worker
  cargo test --locked -p mn-train -- --include-ignored   -> 74/74 PASS
MN_CUDA_WORKER=.../mn-cuda-worker
  cargo test --locked -p mn-core --test n09_resident     -> 17/17 PASS
MN_CUDA_WORKER=.../mn-cuda-worker
  cargo test --locked -p mn-core --test n09_vm_resident  -> 12/12 PASS
cargo test --locked -p mn-core --test n25_bitlinear --test n26_distill --test n27_audit --test transformer
                                                       -> 5+6+9+2 PASS

# Real NEXUS Nano training (data/med450.txt, 28158 bytes, English+Mongolian)
./target/release/mn-train nano-train data/med450.txt data/real_model.mn --steps 20 --size smoke --seed 42 --rate 0.001
  -> step=20 loss=4.729353 (ehelgiin 5.84-s bogojnoo), 105.6 s
./target/release/mn-train nano-resume data/real_model.mn data/real_model_resumed.mn data/med450.txt --steps 10 --rate 0.001
  -> step=30 loss=4.0229826 (checkpoint resume ajillaj bna)
./target/release/mn-train nano-train data/med450.txt data/real_model_det.mn --steps 20 --size smoke --seed 42 --rate 0.001
  -> step=20 loss=4.729353 (determinism: ideeltei ugui)
./target/release/mn-train nano-generate data/real_model_resumed.mn "Монгол" --bytes 40 --seed 1
  -> deterministic byte output
```

Numerical tolerances: BF16 forward/backward vs CPU within ~0.001 eval loss; T=2 distillation soft/hard CE within stated tolerance; ternary absmean STE grads finite.

Pre-existing failures unrelated to nano work (bitlm temp-dir/PID-reuse isolation): bitlm_config_binding, bitlm_loss_replay_and_tamper.
Not executed / blocked: `cargo test --workspace --locked --no-run` FAIL (s02.rs 5× E0425); Tensor-Core profiler (no ncu/nsight).

---

## E. Performance evidence (Performance evidence)

- CPU Nano `abababab` 2 steps: eval loss 5.0292344, checkpoint 277,353,192 bytes, split resume identical.
- Nano head-adapter CPU: rank 2, alpha 4, 33,450 byte adapter MNMF; hard CE 5.198499 → 5.166519 (2 updates); mixed loss 2.600092 → 2.574293 (4 updates). Different objectives, not compared.
- **Real NEXUS Nano smoke training (data/med450.txt, 28158 bytes): 20 steps loss 5.84→4.729353, 105.6 s (~5.3 s/step, release). Resume 10 more steps: step=30 loss=4.0229826. Retrain identical loss 4.729353 (determinism).**
- Peak child RSS ~969,620 KiB across smoke + benchmark.
- No baseline speedup claim. No Tensor-Core throughput claim (unverified).

---

## F. Security findings (Security findings)

- MNMF v1 loader: every single-byte corruption/truncation rejected; 256 deterministic mutations never panic.
- libfuzzer lexer 1000 + parser 1000 runs: no crashes. Not exhaustive coverage claim.
- `cargo audit --no-fetch`: no vulnerabilities against 1651 cached advisories (freshness unknown).
- Checkpoint write: temp file + sync + rename/link (atomic). No power-loss durability claim.
- No custom cryptographic primitives. Ephemeral signing tested; production signature requires authorized identity (not supplied).

---

## G. Release readiness (Release readiness)

- Same-host two target-dir release builds byte-identical (SHA-256 match).
- SBOM: `release/SBOM.spdx.json` (SPDX), 25 production Cargo packages verified. CUDA system libs outside SPDX inventory.
- Model card: `NEXUS_MODEL_CARD.md` (labeled, no fictitious training results).
- Signing: ephemeral only; production signing BLOCKED (no authorized identity).
- Reproducibility: same-host verified; cross-host NOT verified.
- Release: HOLD.

---

## H. Training readiness (Training readiness)

| Model | Size | Init | Train | FT | Infer | Notes |
|-------|------|------|-------|-----|-------|-------|
| NEXUS Smoke | tiny | ✅ | ✅ (CPU) | ✅ | ✅ | ✅ | Verified |
| NEXUS Nano smoke | 36,936 params | ✅ (CPU) | ✅ (CPU, real data 20+10 steps) | ✅ (resume) | ✅ (CPU generate) | GRU+scalar-context, not full Transformer; loss 5.84→4.02 verified |
| BitLinear ternary | experimental | ✅ (CPU) | ✅ (11-weight QAT) | ❌ | ✅ (CPU) | Binary demo, no byte LM |
| Distillation/LoRA | demo | ✅ (CPU) | ✅ (head-only) | ❌ | ✅ (CPU) | head-adapter, optional teacher |

Only CPU qualification executed for real training. CUDA: head GEMM offload per token via --backend cuda; forward_cuda_full delegates to CPU (end-to-end GPU training NOT claimed, honest).

---

## I. Concurrent work protection (Concurrent work protection)

Preserved, untouched: `s02.rs`, `bootstrap/`, `S01_*.md` (untracked docs staged by user, not committed by me). No destructive git operations. No force push. Working tree left uncommitted; commit/push require user authorization.

---

## J. Final verdict (Final verdict)

**PARTIALLY_IMPLEMENTED / QUALIFIED_WITH_LIMITATIONS.**

Not `FULLY_QUALIFIED` because:
1. Tensor-Core GEMM utilization has no profiler evidence (`ncu`/`nsight-compute` not installed).
2. No trained ~11M NEXUS Nano model exists (real smoke training verified on 36,936-param model; 11M config too slow for full run on this hardware: hid=1792 ~784x per-step cost vs smoke).
3. Production release signing identity not supplied; release HOLD.
4. `cargo test --workspace --locked --no-run` blocked by protected `s02.rs` (5 E0425).
5. No `git push` performed (requires user authorization).
6. 1 pre-existing clippy `bitlm.rs:265` map_flatten + 2 pre-existing bitlm test failures (unrelated to nano work, untouched per protected-work policy).

Next actionable items (require user decision):
- Install `ncu`/`nsight-compute` to verify Tensor Core, or mark `mixed-precision` Tensor-Core path `IMPLEMENTED_UNVERIFIED`.
- Supply production signing identity to unblock N28 release.
- Resolve `s02.rs` E0425 (do not edit `s02.rs`; implement missing `engine::set_host_directory`/`engine::run_with_args` compiler features).
- Authorize `git commit`/`git push` to `origin/main`.

---

## K. 2026-12-18 шинэчлэл — Stage M/N (энэ хэсэг нь дээрх хуучин тоог дарж бичнэ)

> **Чухал:** Энэ хэсэг нь 2026-12-18-ны шинэ ажиллагааны баталгаатай дүн юм. Дээрх А–Ж
> хэсгийн зарим хуучин тоо (жишээ нь «74 тест», «2 pre-existing bitlm алдаа», «s02.rs
> 5×E0425») **хуучирсан**. Зөрчил гарвал энэ К хэсгийг баримтална.

### K.1 Шинээр хийгдсэн (COMPLETED_VERIFIED)

1. **Адаптив техник хангамжийн хуваарьлагч** — `crates/mn-train/src/scheduler.rs`
   - `mn_core::hardware::detect()`-ээр бодит CPU feature (AVX2/FMA/AVX-VNNI) ба
     `nvidia-smi` GPU-г уншина; байхгүй төхөөрөмжийг таамаглахгүй.
   - `u128` checked арифметикаар жин/master/градиент/AdamW/активацийн санах ойг тооцно.
   - CPU эсвэл GPU, precision (fp32/bf16/fp16/ternary), micro-batch, gradient
     accumulation, activation checkpointing-ийг сонгож, шалтгааныг `reason`-д бичнэ.
   - Хүссэн backend боломжгүй бол **шууд алдаа**; чимээгүй CPU fallback байхгүй.
   - 15 unit тест. `mn-train plan PROFILE ...`, `mn-train qualify ...` командууд.
2. **Прогрессив элсэлт (memory admission)** — 10 зорилтот хэмжээ (36.9k … 1b).
   Бодит RTX 4050 (5785 MiB free)-д 300M хүртэл багтана, 1B багтахгүй.
3. **Gradient accumulation + global-norm clipping + NaN/Inf илрүүлэлт** —
   `nano::train_accum_on`; `accum==1, clip==0` нь `train_on`-той **байт-ижил** (тестээр
   батлагдсан). CLI `--accum/--clip`. Determinism: ижил sha256.

### K.2 Баталгаатай тестийн дүн (2026-12-18, энэ sessionд дахин ажиллуулсан)

```
cargo fmt --all -- --check                                   -> PASS
cargo clippy --workspace --all-targets --locked -- -D warnings -> PASS (0 warning)
MN_CUDA_WORKER=.../mn-cuda-worker \
  cargo test --workspace --locked -- --include-ignored      -> бүгд OK, 0 failed
```

Гол тоо: **mn-train 96/96**, scheduler 15, accumulation 4, s02 28, n09 9,
 n09_resident 17, n09_vm_resident 12, n25_bitlinear 5, n26_distill 6, n27_audit 9,
transformer 2, cuda_session 1. Бүх workspace тест ногоон.

### K.3 Прогрессив элсэлтийн хүснэгт (seq=1024, batch_tokens=4096, auto)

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

1B-ийн алдаа: `static state 15259 MiB + reserve exceeds cpu budget 3621 MiB`.
Энэ нь **зөвхөн санах ойн элсэлт**; convergence/thermal/throughput-ийг батлаагүй.

### K.4 Шударга хязгаарлалт (шударга, батлагдаагүй зүйлс)

- Planner нь **зөвхөн төлөвлөлт**; `plan`/`qualify` нь сургалт **гүйцэтгэхгүй**.
  `est_seconds_per_step` нь зөвхөн `--tflops` өгсөн үед гарна (таамаг, хэмжилт биш).
- Nominal (>11.6M) профильд активацийн загвар нь нэг давхаргын өргөний **прокси**.
- Accumulation нь **нэг документ/микро-алхам**; multi-sequence micro-batch цикл
  холбогдоогүй.
- Activation checkpointing/CPU offload нь зөвхөн төлөвлөгдөнө, бодит гүйцэтгэлгүй.
- **GPU packed-ternary kernel: `NOT_IMPLEMENTED`** (зөвхөн scalar CPU ternary).
  2-bit хадгалалт нь 2-bit compute/хурдны баталгаа биш.
- **Бүрэн QLoRA / full-model LoRA / GPU-resident adapter: `NOT_IMPLEMENTED`**
  (зөвхөн Nano head-LoRA + NF4 демо).
- **Нэгдсэн typed training graph: `NOT_IMPLEMENTED`** (Nano/BitLM/nexus тусдаа).
- 10M+ хэмжээний бодит convergence сургалт хийгдээгүй (зөвхөн элсэлт).
- Tensor Core profiler counter: `ncu`/`nsight-compute` байхгүй → `IMPLEMENTED_UNVERIFIED`.
- 1B сургалт энэ төхөөрөмжид боломжгүй (статик төлөв ~15.3 GiB).
- Гадаад cuBLAS TFLOPS (FP32/TF32/FP16/BF16) нь **техник хангамжийн чанарын шалгалт**,
  `.mn` runtime-ийн хэмжилт **биш**.
- `git commit/push/sign` хийгээгүй (хэрэглэгчийн зөвшөөрөл шаардлагатай).

### K.5 Дүгнэлт (шинэчилсэн)

**Stage M/N: COMPLETED_VERIFIED** (scheduler/planner/qualification/accumulation).
Ерөнхий төлөв: `PARTIALLY_IMPLEMENTED / QUALIFIED_WITH_LIMITATIONS` хэвээр. Release: HOLD.
Дэлгэрэнгүй: `ADAPTIVE_SCHEDULER_REPORT.md`, `LOW_VRAM_ENGINE_REPORT.md`,
`TERNARY_GPU_REPORT.md`, `QLORA_IMPLEMENTATION_REPORT.md`, `KNOWN_LIMITATIONS.md`,
`.mn-progress/MASTER_EXECUTION_STATE.json`.

---

## L. 2026-12-18 шинэчлэл — Stage O–W (энэ хэсэг нь зөрчилтэй хуучин тоог дарж бичнэ)

> **Чухал:** Доорх нь Stage O–W-ийн бодит гүйцэтгэлийн дүн. Ихэнх том шат
> `NOT_IMPLEMENTED` хэвээр; зөвхөн Stage P/Q-ийн нэг хэсэг бодитоор ажиллана.
> Энэ нь «төлөвлөлт ≠ гүйцэтгэл», «элсэлт ≠ сургалт» гэсэн зарчмыг баримтална.

### L.1 Шинээр гүйцэтгэсэн (COMPLETED_VERIFIED)

1. **Цонхт (windowed) stateful truncated BPTT** — `nano::train_windows_on` +
   `forward_segment(h0)`:
   - Баримт бүрийг `window` токены цонх болгон хувааж, GRU далд төлөвийг цонхны
     хооронд зөөнө; баримтын хил дээр тэглэнэ (causal/document isolation хадгалагдана).
   - Арын тархалт цонхны хил дээр таслагдана; идэвхжлийн санах ой нэг цонхоор
     хязгаарлагдана (бүхэл баримтын оронд).
   - Цонхны градиент `window_tokens / document_tokens`-оор жинлэгдэнэ.
   - `window >= бүх баримтын урт` үед үр дүн `train_on`/`train_accum_on`-той
     **байт-ижил**.
   - Checkpoint баримтын хил дээр → resume нь тасралтгүй сургалттай ижил.
   - CLI `--window N` (0 унтраалт, >=2 асаалт; 1 → exit 2). CudaFull дээр тодорхой
     алдаа, чимээгүй fallback байхгүй.
   - **5 тест** нэмэгдэв.
2. **CudaFull forward/backward-ийн f64 upload засвар** — зэрэгцээ ажиллагааны
   дутуу үлдсэн `f32→f64` хөрвүүлэлтийг гүйцээж (`hb_h ?`, h0/x/ctx f64),
   хуучирсан `tools/cuda/mn-cuda-worker`-ийг одоогийн `worker.cpp`-оос дахин
   бүтээв. Үүний үр дүнд ignored `cuda_full_bptt_matches_cpu` **PASS** болов.
   (Хуучин worker-т `sigmoid` resident op байгаагүй → `E_CUDA invalid resident operation`.)

### L.2 Баталгаатай тестийн дүн (2026-12-18, дахин ажиллуулсан)

```
cargo fmt --all -- --check                                    -> PASS
cargo clippy --workspace --all-targets --locked -- -D warnings -> PASS (0 warning)
MN_CUDA_WORKER=.../mn-cuda-worker \
  cargo test --workspace --locked -- --include-ignored      -> бүгд OK, 0 failed
```

Гол тоо: **mn-train 101/101** (96 baseline + 5 windowed), s02 28, n09 9,
 n09_resident 17, n09_vm_resident 12, n25 5, n26 6, n27 9, transformer 2, cuda_session 1.
CLI windowed smoke: `step=4 loss=5.5749593`, хоёр ажиллагааны sha256 ижил
(`d6d068c9…`); `--window 1` → exit 2, файл бичихгүй.

### L.3 Stage O–W-ийн бодит төлөв

| Stage | Төлөв | Тайлбар |
|---|---|---|
| O — Unified typed graph | `NOT_IMPLEMENTED` | Nano/BitLM/nexus тусдаа; нэгдсэн graph IR байхгүй |
| P — GPU-resident forward | `IMPLEMENTED_PARTIAL` | CudaFull forward+backward MNG3/MNG4 дээр ажиллана; гэхдээ per-token host round-trip, жин дахин upload, backward тусдаа session, AdamW CPU дээр |
| Q — Low-VRAM engine | `IMPLEMENTED_PARTIAL` | Windowed truncated BPTT + accumulation + clipping бодитоор; checkpointing/recompute, multi-sequence microbatch, CPU offload, OOM recovery `NOT_IMPLEMENTED` |
| R — GPU packed ternary | `NOT_IMPLEMENTED` | Зөвхөн scalar CPU ternary |
| S — Full LoRA/QLoRA | `NOT_IMPLEMENTED` | Зөвхөн Nano head-LoRA + NF4 демо (`EXPERIMENTAL`) |
| T — Runtime adaptive scheduler | `NOT_IMPLEMENTED` | `scheduler.rs` нь статик planner |
| U — Progressive real training | `IMPLEMENTED_PARTIAL` | Smoke бодит сургалт; 100k+ зөвхөн элсэлт; 300M BF16 ceiling, 1B боломжгүй |
| V — Native performance qualification | `NOT_IMPLEMENTED` | Шинэ цонхт замын release benchmark байхгүй |
| W — N28 final qualification | `IMPLEMENTED_PARTIAL` | Docs/registry/state шинэчлэгдсэн; signing/push BLOCKED |

### L.4 Шударга хязгаарлалт

- Windowed BPTT нь **таслагдсан** арын тархалт; `window < doc_len` үед бүрэн BPTT-ээс
  ялгаатай (энэ нь зориудын зан төлөв, тестээр баталсан).
- CudaFull нь «бүрэн GPU training» биш: идэвхжлүүд токен бүрд host руу буцаж,
  жин forward бүрд дахин upload, optimizer CPU дээр. Үүнийг бүрэн GPU гэж **тооцохгүй**.
- GPU packed ternary, бүрэн QLoRA, нэгдсэн graph, runtime adaptive scheduler,
  release benchmark нь `NOT_IMPLEMENTED`.
- 10M+ хэмжээний convergence сургалт хийгдээгүй (зөвхөн элсэлт).
- Гадаад cuBLAS/OpenVINO хэмжилт нь `.mn` runtime-ийн хэмжилт биш.
- `git commit/push/sign` хийгээгүй (зөвшөөрөл шаардлагатай).

### L.5 Дүгнэлт

Stage P/Q-ийн нэг хэсэг нь `COMPLETED_VERIFIED` (windowed BPTT, CudaFull f64 засвар),
бусад нь `IMPLEMENTED_PARTIAL` эсвэл `NOT_IMPLEMENTED`. Ерөнхий төлөв:
`PARTIALLY_IMPLEMENTED / QUALIFIED_WITH_LIMITATIONS`, Release: **HOLD**.

## Stage P — MNG4 document residency (supersedes previous v4 worker results)

Rebuild worker and PTX together using the v4 commands above with target/stage-p instead of target/replay. Ops 8–12 keep gathered inputs, GRU gates, states, patch fusion and logits on device through reverse. FP32 compute on BF16-rounded parameters; no mixed-precision acceleration claim. One session per document, 1–1024 prediction steps, 48 arena slots, 192 MiB and 2 billion work caps. Parameters are uploaded again for the next document. Loss and final gradients return to CPU; optimizer, clipping and accumulation remain CPU. No GPU window support.

Repeat v4 training commands with --size smoke. 36936 parameters, data/tiny_test.txt, step 3 loss 5.4848146, step 6 loss 5.3779464, cmp 3+3 vs 6 exit 0. data/two_docs.txt CPU and cuda-full eval both printed 5.5896845. Gradient absolute error <2e-6 and loss <5e-6 on three tiny inputs; three compute-sanitizer memcheck summaries with zero errors. Workspace 435 passed + 33 ignored, 468 passed including GPU. No timed speedup or VRAM claim.

## Stage P — persistent training, supersedes document-only results

Нэг train/resume дуудлагын турш FP32 жин, moment, градиент хуримтлал, clipping, AdamW GPU дээр хадгалагдана. Host нь дараалал, bias correction болон эцсийн checkpoint-ийг удирдана. 435 default pass + 35 ignored; 470 pass including GPU. Strict C++, PTX, fmt/check/all-target clippy, release, 4/6-update memcheck pass. 1024-byte budget rejected with E_CUDA and no checkpoint. Reproduction: tools/cuda/README.md; counters and replay: GPU_TRAINING_BENCHMARKS.md. Not native BF16/FP16 recurrent arithmetic; not 11M or production qualification.

## Stage P mixed precision and admission — supersedes previous FP32-only limits

MNG4 persistent Nano: device forward, reverse, accumulation, clipping, FP32 AdamW, deterministic replay. Optional BF16/FP16 WMMA forward with FP32 accumulation; backward is FP32. Explicit 512 MiB budget requires 1 GiB extra free. 11,556,360 parameters: two BF16 fixture updates across restart, not corpus training. ncu 2026.4.1 ERR_NVGPUCTRPERM: runtime utilization unverified. BF16 large fixture on data/tiny_test.txt: 5.580988 then 5.449479, peak arena 280531156 bytes. Evaluation on data/two_docs.txt rejected by work cap. Separate UTF-8 fixture `Сайн байна уу? Hello, Mongolia!` plus LF (43 bytes): BF16 loss 5.4677258 vs CPU 5.467743. See tools/cuda/README.md and GPU_TRAINING_BENCHMARKS.md. N28 remains HOLD.
