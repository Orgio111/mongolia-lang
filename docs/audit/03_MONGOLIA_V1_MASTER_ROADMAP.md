# 03. Mongolia v1.0 Мастер Төлөвлөгөө (Дахин Бичилтгүй / Brownfield Roadmap)

**Суурь хувилбар:** `0.4.0-dev.3` (`ddcfc08`)  
**Зарчим:** **Zero-Rewrite (Дахин бичихгүй)** — Одоо ажиллаж буй бүх Rust болон `.mn` модулиудыг хадгалж, `KEEP` / `EXTEND` / `WRAP` / `RETIRE_STUB` стратегиэр үе шат бүрээр хамаарлын зөв дарааллаар **Mongolia v1.0** хүргэх.

---

## 1. Хөрөнгө Хадгалах Зураглал (Asset Preservation Map — Zero Rewrite)

| Бүрэлдэхүүн | Шийдвэр | Үндэслэл ба эхлэх стратеги |
|---|---|---|
| `mn-core/src/frontend/{lexer,format}.rs`, `diagnostics.rs` | **`KEEP`** | 100% EN↔MN round-trip, NFC/TR39, JSON/байт-span оношилгоо бүрэн шалгагдсан (`05_mn_sources_run.log`). Эвдэхгүй! |
| `mn-cache` (230 LOC) | **`KEEP`** | FIPS 180-4 SHA-256 + span-гүй EN==MN кэш (`3/3` тест, 5/5 хос parity). |
| `mn-verify` (829 LOC) | **`KEEP`** | `i128` интервал гэрээний шалгагч (`3/3` тест, `#![forbid(unsafe_code)]`). Хожим SMT өргөтгөл feature flag-ээр нэмж болно. |
| `mn-core/src/simd.rs` (1,571 LOC), `model_format.rs` | **`KEEP`** | AVX2/FMA/VNNI dispatch ба MNMF формат (`n08.rs`, `n01.rs`, `n25_bitlinear.rs` PASS). |
| `MNBC 1..=18` decoder (`engine/machine/codec.rs`) | **`KEEP`** | Хуучин хувилбарын нийцтэй байдлыг (`AGENTS.md` гэрээ) хадгална; зөвхөн MNBC 19+ өргөтгөл нэмнэ. |
| `mn-core` (`checker`, `hir`, `autodiff`, `runtime`, `execute`) | **`EXTEND`** | Multi-param/tensor-graph AD, N-D strided TIR, `Stmt::Spawn`-ийн жинхэнэ thread-pool (deterministic горим хадгалаад), Rust VM хурдасгал (`fib(22)` 37.5ms → <15ms). |
| `mn-cli` (1,798 LOC) | **`EXTEND`** | `mn repl` `defs` алдааг засах; `pkg`, `doc`, `lint`, `lsp`, `debug`, `bench`, `ai train` дэд командуудыг нэгдсэн `mn` дор нэгтгэх. |
| `mn-ffi` (1,075 LOC) | **`EXTEND`** | Статик bindgen (7 файл PASS) дээр нэмээд `.mn` VM дотор аюулгүй C `.so`/`.dll` динамик дуудах ABI нэмэх. |
| `mn-lsp` (829 LOC) | **`EXTEND`** | Single-file-ээс multi-file workspace index рүү өргөтгөх; `mn-debug` stepper-ийг `execute_traced_locals`-ийг боосон JSON-RPC DAP (`mn-dap`) болгох. |
| `mn-train` (10,198 LOC) | **`EXTEND`** | `model.rs` VM-ийн batch бүрт `.mn` текст үүсгэдэг замыг compile-once MIR/TIR graph-ээр солих; `nano.rs` дээр KV cache, rsLoRA/QLoRA, DDP all-reduce нэмэх. |
| `selfhost/src/*.mn` (16 файл, 13,296 LOC) | **`EXTEND`** | `stage1 == stage2 == stage3` 3-way fixed point-ийг **алдалгүйгээр** Universal Stage 1–4 (`comptime`, `match_bits`, `Channel`, `requires`/`ensures`, `import "..."`) + `grad()`-ийг strangler-fig parity тестээр шатлан нэвтрүүлэх; дараа нь Windows PE / macOS Mach-O emitter. |
| `rust_core` (`omni_rust_core`, 1,701 LOC) | **`WRAP`** | Одоо тусдаа workspace (`9/9` тест PASS, `430K` `.so`). Устгахгүйгээр `mn-core`/`mn-train`-тэй optional Cargo feature эсвэл workspace member болгож AVX2 ternary/SyncSlot цөмийг холбох. |
| `tools/cuda/` (`mn-cuda-worker`, MNG3) | **`WRAP`** | Repo-д коммитлогдсон `mn-cuda-worker`/`mn19.ptx`-ийг release artifact болгон салгаж, C++ worker-ийг албан ёсны `DeviceBackend` trait ба persistent VRAM pool-оор боох. |
| `crates/mn-backend-openvino` | **`WRAP`** | Optional `--features sdk` адаптераар нь хэвээр үлдээж, default workspace build-ээс тусгаарлагдсан байдлыг хадгалах. |
| `scripts/mn_package.py` | **`WRAP`** | Lockfile/manifest/офлайн форматыг хадгалаад `mn pkg` native Rust дэд команд руу шилжүүлэх. |
| `bootstrap/mn/*.mn` (10 файл, 5,075 LOC) | **`RETIRE_STUB`** | Хуучин S02 RPN/C демо. `selfhost/src/` parity шалгагдмагц `docs/archive/` эсвэл `archive/s02-bootstrap/` руу архивлах. |
| `crates/mn-core/src/shape.rs` (23 LOC) | **`RETIRE_STUB`** | Ашиглагддаггүй `Symbol`/`Runtime` stub — Phase 1-д жинхэнэ TIR shape solver-т холбох эсвэл солих. |
| `crates/mn-core/src/engine/kernel.rs` (83 LOC) | **`RETIRE_STUB`** | `tile_buf[tid] = tile_buf[tid];` no-op WGSL загвар — Phase 3-д бодит MLIR/WGSL lowering-оор солих (түр хугацаанд experimental гэж тод тэмдэглэх). |
| `tools/webgpu/mn-webgpu-worker` (Python) | **`RETIRE_STUB`** | Зөвхөн `transpose` (op 7) дэмждэг скрипт — Phase 4-д native Rust `wgpu`/Vulkan worker-ээр солих. |
| `std/tensor.mn` (4 LOC), `std/ai/transformer.mn` (3×8) | **`RETIRE_STUB`** | Hardcoded хэмжээг ерөнхий N-D/parameterized stdlib болгон өргөжүүлэх (хуучин 2×2 / 3×8-ийг regression тестэд үлдээх). |
| Root хог (`data/*.mn` 17 MiB, `fact.mn`, `entry_test/`, `hello/`, 291 `.md`) | **`RETIRE_STUB`** | `data/*.mn` → `.mnmf` болгон нэрлэж эсвэл test fixture руу зөөх (checksum-ийг сэргээх), scratch `.mn` устгах, хуучин `PHASE_8..25`/`C01..C20` тайлангуудыг `docs/archive/` руу цэгцлэх. |

---

## 2. Үл Ухрах Гэрээ (Non-Regression Contract) ба Орчны Ангилал

Коммит **бүр** дараах суурь шаардлагуудыг **100% ногоон** байлгах ёстой:
1. `cargo test --workspace --locked` — `468+ passed, 0 failed` (`ignored` тоо зөвхөн буурна!).
2. `cargo test --manifest-path rust_core/Cargo.toml --locked` — `9+ passed, 0 failed`.
3. `bash selfhost/verify_independence.sh` — `EXIT=0`, 3-way fixed point `stage1 == stage2 == stage3`.
4. `MNBC 1..=18` уншигчийн нийцтэй байдал болон EN↔MN хос хэлний SHA-256 parity (5/5+ universal хос).
5. `python3 scripts/release/verify_docs.py target/release/mn` ба `python3 scripts/release/check_sbom.py` — `EXIT=0`.

**Ажлын гүйцэтгэлийн орчны шошго:**
- **`[HOST-VERIFIABLE NOW]`** — Энэ Linux x86_64 Xeon (AVX2/FMA) машин дээр шууд баталж болно.
- **`[TOOLCHAIN-INSTALLABLE ON LINUX]`** — CI/container дээр LLVM 19.1.7, `wasmtime`, `cargo-fuzz`, `numpy`/`pytest`/`torch` суулгаж батална.
- **`[CI / CROSS-TARGET / GPU RUNNER]`** — NVIDIA GPU (`sm_80`/`sm_89`), Vulkan ICD, OpenVINO NPU, Windows MSVC, macOS ARM64, Linux ARM64, олон GPU кластер шаардлагатай.

---

## 3. Хамаарлын Дараалал (Critical Path DAG)

```mermaid
flowchart TD
    P0["Phase 0: Эрүүл мэнд, SBOM, REPL, Doc & Workspace нэгтгэл"]
    P1["Phase 1: Spec v1.0 хөлдөөх, N-D TIR, Concurrency & AD суурь"]
    P2["Phase 2: Self-Host Parity (Stage-0 ↔ Stage-3) & Cross-OS PAL"]
    P3["Phase 3: Universal Backends (SIMD, MLIR/LLVM 19, Wasm, JIT)"]
    P4["Phase 4: GPU Runtime (CUDA MNG3 Pool, Native WebGPU/Vulkan)"]
    P5["Phase 5: Нэгдсэн AI Engine (Graph AD, KV Cache, QLoRA, BitNet, DDP)"]
    P6["Phase 6: Ecosystem (mn pkg, std v1.0, LSP, DAP, FFI, Security)"]
    P7["Phase 7: v1.0 Release Qualification & Cross-Platform GA"]

    P0 --> P1
    P1 --> P2
    P1 --> P3
    P2 --> P6
    P3 --> P4
    P3 --> P5
    P4 --> P5
    P5 --> P7
    P6 --> P7
    P2 --> P7
```

---

## 4. Үе Шат Бүрийн Дэлгэрэнгүй Төлөвлөгөө (Phases 0–7)

### Phase 0: Репозиторийн Эрүүл Мэнд, SBOM, REPL ба Workspace Нэгтгэл (`1–2 долоо хоног`) `[HOST-VERIFIABLE NOW]`
- **Хүрэлцэх файлууд:** `release/SBOM.spdx.json`, `crates/mn-cli/src/main.rs` (`repl`), `data/*.mn`, `tools/cuda/README.md`, `Cargo.toml`, `docs/archive/`, `README.md`, `EXPANSION_V3_MATRIX.md`.
- **Эвдэхгүй файлууд:** `crates/mn-core/src/frontend/{lexer,format}.rs`, `crates/mn-cache/`, `crates/mn-verify/`.
- **Урьдчилсан нөхцөл:** Байхгүй.
- **Жижиг даалгаврууд:**
  1. `python3 scripts/release/inventory.py` ажиллуулан `release/SBOM.spdx.json`-д `mn-cache`, `mn-ffi`, `mn-verify` болон `Cargo.lock` SHA-256 шинэчлэх (`#44`).
  2. `crates/mn-cli/src/main.rs:754-845` (`mn repl`)-ийн `fn`/`struct`/`enum` олон мөрт `defs` хадгалах алдааг засах (`#41`).
  3. `tools/cuda/mn-cuda-worker`, `mn19.ptx` болон `data/*.mn` (17 MiB, эвдэрсэн checksum) файлуудыг release/fixture бодлогоор цэгцлэх, `.mnmf` өргөтгөлтэй болгох (`#43`).
  4. `rust_core`-ийг optional feature/adapter-ээр CI-д оруулж, `README.md` ба `EXPANSION_V3_MATRIX.md`-ийг `0.4.0-dev.3` бодит төлөвтэй нийцүүлэх; 200+ хуучин `PHASE_*.md` файлыг `docs/archive/` руу зөөх (`#41`, `#43`).
- **Эрсдэл / Rollback:** Бага. Doc/SBOM коммит тусдаа; rollback нь энгийн `git revert`.
- **Exit Gate:** `python3 scripts/release/check_sbom.py` → `EXIT=0`; `mn repl` `fn sq(x: i64) -> i64 { return x * x; }\nsq(7)` → `49`; `cargo test --workspace --locked` + `rust_core` 100% PASS.

### Phase 1: Хэлний Цөм v1.0, N-D Tensor IR (TIR), Бодит Concurrency ба Verification (`3–4 долоо хоног`) `[HOST-VERIFIABLE NOW]`
- **Хүрэлцэх файлууд:** `crates/mn-core/src/shape.rs`, `engine/{hir,checker,runtime,tensor,kernel}.rs`, `engine/autodiff/`, `crates/mn-verify/`, `LANGUAGE_SPECIFICATION.md`.
- **Эвдэхгүй файлууд:** `MNBC 1..=18` decoder (`engine/machine/codec.rs`).
- **Урьдчилсан нөхцөл:** Phase 0.
- **Жижиг даалгаврууд:**
  1. `shape.rs` (`Symbol`/`Runtime`)-ийг N-D strided/broadcasting Tensor IR (`TIR`) болгон хөгжүүлэх (`#03`, `#29`, `#34`).
  2. `Stmt::Spawn`-ийг `checker.rs:676-685`-ийн `if true` загвараас салгаж, `hir::End::Spawn` + opt-in deterministic / OS-thread pool горимтой болгох (`#15`).
  3. `mn-core/src/engine/autodiff/`-ийг **multi-parameter & control-flow** reverse-mode graph AD болгон өргөжүүлэх (`#34`, `#37`).
  4. `mn-core` VM гүйцэтгэлийн гажуудлыг засах (`fib(22)` `37.52ms` → AST interp `27.40ms`-аас хурдан болгох) (`#06`, `#08`).
  5. `comptime`-д string/tensor constant болон `mn-verify`-тай холбоотой bounds-check арилгалтыг MIR руу дамжуулах (`#04`, `#11`, `#12`, `#45`).
  6. `std/tensor.mn`, `std/sync.mn`-ийг ерөнхий N-D/thread-safe API болгон өргөтгөх (`#01`, `#02`, `#05`, `#46`).
- **Эрсдэл / Rollback:** Өндөр. Feature flag (`--features tir-v1`) ба `MNBC 19` хувилбараар тусгаарлаж, алдаа гарвал MNBC 18 зам руу буцна.
- **Exit Gate:** Multi-param AD finite-diff `< 1e-6`, N-D broadcast/stride тестүүд 100% PASS, `fib(22)` VM < interp, `spawn` параллель stress test 1000/1000 race-free.

### Phase 2: Компилятор Нэгтгэл (`mn-core` ↔ `selfhost/src/`) ба Cross-OS PAL (`4–6 долоо хоног`) `[HOST-VERIFIABLE NOW]` / `[CI / CROSS-TARGET]`
- **Хүрэлцэх файлууд:** `selfhost/src/{unicode,lexer,parser,sema,mir_ssa,codegen_x86_64,codegen_aarch64,elf_linker,runtime_native,tools}.mn`, `bootstrap/mn/` (архив).
- **Эвдэхгүй файлууд:** `selfhost/verify_independence.sh` 3-way fixed-point шалгалт.
- **Урьдчилсан нөхцөл:** Phase 1 Spec v1.0 хөлдөөсөн байх.
- **Жижиг даалгаврууд:**
  1. `selfhost/src/`-д Universal Stage 1–4 синтакс (`|>`, `0x`/`0b`, `match_bits`, `comptime`, `requires`/`ensures`, `import "c:/py:"`, `Channel`, `@tile`, `f8_e4m3`/`i4`/`trit`, `SIMD`) ба `grad()`/`jvp()`/`vjp()` нэмэх — strangler-fig тестээр бүх `examples/universal/*` ба `phase14` дээр Stage-0 == Stage-3 parity (`#03`, `#04`, `#06`, `#50`).
  2. Хуучирсан `bootstrap/mn/*.mn` (S02) демог `archive/s02-bootstrap/` руу зөөж төлөвийг цэгцлэх (`#50`).
  3. Cross-OS PAL: Linux AArch64 runtime тест `[CI / CROSS-TARGET]`, дараа нь Windows PE64 ба macOS ARM64 Mach-O emitter (`#17`, `#50`).
  4. Cargo-free суурилуулагч (`installers/install.{sh,ps1}`) дээр `stage3_mn` багцлах (`#43`, `#50`).
- **Эрсдэл / Rollback:** Өндөр. `stage1 == stage2 == stage3` эвдсэн PR-г CI автоматаар хаана.
- **Exit Gate:** `stage3_mn check` бүх 5 `examples/universal/*_en.mn` + `phase14/energy.mn` → `EXIT=0`; `selfhost/verify_independence.sh` → `EXIT=0` (3-way bit-for-bit fixed point).

### Phase 3: Universal Backend Lowering — SIMD, MLIR/LLVM 19, Wasm & JIT (`4–5 долоо хоног`) `[TOOLCHAIN-INSTALLABLE ON LINUX]`
- **Хүрэлцэх файлууд:** `crates/mn-core/src/engine/kernel.rs`, `engine/machine/mlir/`, `crates/mn-cli/src/mlir.rs`, `crates/mn-cli/src/native/`, `rust_core/src/`.
- **Урьдчилсан нөхцөл:** Phase 1 TIR.
- **Жижиг даалгаврууд:**
  1. `kernel.rs`-ийн no-op `tile_buf[tid] = tile_buf[tid]` загварыг жинхэнэ loop/tile CPU SIMD (`mn-core/src/simd.rs` + `rust_core` ternary AVX2) болон хүчинтэй WGSL codegen болгон солих (`#07`, `#17`, `#34`).
  2. CI/Linux container-д LLVM 19.1.7 суулгаж `scripts/phase16_mlir.py` + `phase17_native.py --all-levels` + `phase16/17/18` бенчмарк батлах (`#07`, `#08`, `#47`).
  3. Optional JIT tier (Cranelift эсвэл LLVM ORC) RFC + feature-gated прототип (`#06`).
  4. `mn-core/src/engine/machine/lower.rs` optimizer pass pipeline (`#08`).
- **Эрсдэл / Rollback:** Дунд. Default Cargo build нь LLVM-ээс хамаарахгүй хэвээр байна (`AGENTS.md`).
- **Exit Gate:** `mn emit-mlir` + `mn build --target cpu` Linux LLVM 19 CI дээр `EXIT=0`; `phase17_native.py` 100% PASS; `mn kernel-ir` no-op мөргүй, `naga`/WGSL validator давсан байх.

### Phase 4: Heterogeneous GPU Runtime ба Capability Contract (`4–6 долоо хоног`) `[CI / CROSS-TARGET / GPU RUNNER]`
- **Хүрэлцэх файлууд:** `crates/mn-core/src/engine/{device,resident}.rs`, `engine/machine/cuda.rs`, `tools/cuda/`, `tools/webgpu/`, `crates/mn-backend-openvino/`.
- **Урьдчилсан нөхцөл:** Phase 3 TIR & kernel contract.
- **Жижиг даалгаврууд:**
  1. `DeviceBackend` нэгдсэн trait + capability contract (no silent CPU fallback!) ба persistent VRAM arena pool (`#13`, `#18`).
  2. NVIDIA `sm_80`/`sm_89` CI runner дээр `mn-core/tests/n09*.rs` (27 ignored) + `mn-train` CUDA (5 ignored) = **32 ignored тест** ажиллуулах (`#13`, `#18`, `#36`).
  3. GPU backward + fused RMSNorm/RoPE/SwiGLU/AdamW + FlashAttention kernel-үүд, Nsight (`nsys`/`ncu`) хэмжилт (`#18`, `#34`, `#35`, `#47`).
  4. Python transpose-only `tools/webgpu/mn-webgpu-worker`-ийг native Rust `wgpu`/Vulkan compute worker-ээр солих (`#18`).
  5. OpenVINO SDK runner дээр `mn-backend-openvino --features sdk` ба `distributed_conformance.py` шалгах (`#16`, `#19`).
- **Эрсдэл / Rollback:** Өндөр (hardware-dependent). Бүх GPU код feature flag дор байж, CPU-only орчинд цэвэр `E_CUDA`/`E_WEBGPU` алдаа өгнө.
- **Exit Gate:** 32 CUDA тест GPU runner дээр `0 ignored, 0 failed`; native WebGPU/Vulkan `matmul` + `add` + `transpose` parity `< 1e-5`; Nsight profile лог хавсаргагдсан.

### Phase 5: Нэгдсэн Mongolia AI Engine (`4–6 долоо хоног`) `[HOST-VERIFIABLE NOW]` (CPU) / `[GPU RUNNER]` (Scale)
- **Хүрэлцэх файлууд:** `crates/mn-train/src/{model,nano,bitlm,adapter,head_adapter,distill,packed,posttrain,scheduler}.rs`, `std/ai/*`, `rust_core/`, `omni_peb/`.
- **Урьдчилсан нөхцөл:** Phase 1 AD graph (+ Phase 4 GPU acceleration).
- **Жижиг даалгаврууд:**
  1. `mn-train/src/model.rs` VM замын batch бүрт `.mn` текст үүсгэдэг кодыг compile-once MIR/TIR graph execution-ээр солих (`#34`).
  2. `mn ai train|eval|generate|quantize|export` командыг `mn-cli`-д холбож `mn-train`-тай нэгтгэх (`#35`, `#41`).
  3. `std/ai/transformer.mn`-ийн hardcoded 3×8-ийг ерөнхий N-D RMSNorm/RoPE/GQA/SwiGLU + Paged/Quantized KV cache болгон өргөжүүлэх (`#35`).
  4. Production LoRA/rsLoRA, QLoRA (NF4 + double-quant), BitNet 1.58b (`rust_core` ternary AVX2 интеграци), checkpoint resume (`#35`, `#36`).
  5. `mn-train` дотор 2-process CPU/GPU gradient all-reduce (DDP / ZeRO-1 суурь) нэмэх (`#16`).
  6. Python CI орчинд `numpy`/`pytest`/`torch` суулгаж `tests/test_*.py` (7 модуль) ба `benchmarks/omni_*_bench.py` сэргээх (`#38`, `#47`).
- **Эрсдэл / Rollback:** Өндөр. Одоогийн `mn-train` `99/99` CPU тестийг регресс хийхгүйгээр feature/module-аар шилжүүлнэ.
- **Exit Gate:** `mn-train` per-batch source-gen `0`; `tiny` Transformer KV cache parity `< 1e-5`; `tests/test_*.py` 100% PASS; `mn ai train` end-to-end checkpoint resume шалгагдсан.

### Phase 6: Universal Developer Ecosystem (`3–4 долоо хоног`) `[HOST-VERIFIABLE NOW]`
- **Хүрэлцэх файлууд:** `crates/mn-cli/`, `crates/mn-lsp/`, `crates/mn-ffi/`, `scripts/mn_package.py`, `editors/`, `release/`.
- **Урьдчилсан нөхцөл:** Phase 2 parity.
- **Жижиг даалгаврууд:**
  1. `scripts/mn_package.py`-ийн lockfile гэрээг хадгалж native Rust **`mn pkg`** (`init/add/build/lock/verify`) бичих (`#43`).
  2. `mn-cli`-д **`mn doc`**, **`mn lint`**, **`mn bench`**, **`mn lsp`**, **`mn debug`** дэд командуудыг залгаж (`tools.mn`/LSP/DAP wrapper) CLI-ийг нэгтгэх (`#41`).
  3. `crates/mn-lsp/src/main.rs`-д multi-file workspace index нэмж, `src/bin/mn-debug.rs`-ийг JSON-RPC DAP сервер (`mn-dap`) болгох (`#41`).
  4. `mn-ffi`-д runtime dynamic C shared library (`.so`/`.dll`) дуудах ABI нэмэх (`#39`).
  5. VS Code extension (`.vsix` — syntax + `mn-lsp` + `mn-dap`) багцлах (`#42`).
  6. Ed25519 release гарын үсэг + `cargo-audit` + reproducible SPDX SBOM pipeline (`#44`).
- **Эрсдэл / Rollback:** Бага-дунд. `scripts/mn_package.py`-ийг fallback болгож 1 minor хувилбарт хадгална.
- **Exit Gate:** `mn pkg/doc/lint/bench/lsp/debug` бүгд `EXIT=0`; DAP `initialize/setBreakpoints/next/evaluate` тест PASS; `check_sbom.py` + `cargo audit` PASS.

### Phase 7: Mongolia v1.0 Release Qualification & GA (`2–3 долоо хоног`) `[CI / CROSS-TARGET]`
- **Хүрэлцэх файлууд:** `V1_LANGUAGE_SPECIFICATION.md`, `V1_RELEASE_READINESS.md`, `V1_COMPATIBILITY_MATRIX.md`, `.github/workflows/*.yml`, `installers/`.
- **Урьдчилсан нөхцөл:** Phases 0–6 бүгд хаагдсан.
- **Жижиг даалгаврууд:**
  1. Mongolia Language Spec v1.0 ба Edition 2026 хөлдөөх (`#01`, `#02`, `#03`).
  2. 2 тусдаа цэвэр Linux/Windows/macOS runner дээр reproducible build + SHA-256 + Ed25519 signature (`#17`, `#43`, `#44`, `#47`).
  3. `cargo-fuzz` 24 цагийн ASan/UBSan кампанит ажил (`#11`, `#45`).
  4. v1.0 benchmark квалификаци ба баталгаажсан Монгол/Англи хэрэглэгчийн баримтжуулалт (`#47`).
- **Exit Gate:** `V1_RELEASE_READINESS.md` = **`GO`**; бүх CI workflows 100% ногоон; 0 unresolved P0/P1 security advisory.

---

## 5. Бүх 50 Албан Ёсны Чиглэлийн Хамрах Хүрээ (Zero Orphaned Gaps)

| Үе шат / Зориулалт | Хамаарах албан ёсны v3.0 чиглэлүүд (`01`–`50`) |
|---|---|
| **Phase 0 (Эрүүл мэнд)** | `#41` (REPL), `#43` (repo/data), `#44` (SBOM) |
| **Phase 1 (Хэл ба Цөм)** | `#01`, `#02`, `#03`, `#04`, `#05`, `#11`, `#12`, `#15`, `#29`, `#31` (crypto hash foundation), `#37`, `#45`, `#46` |
| **Phase 2 (Self-Host & PAL)** | `#06`, `#17`, `#50` |
| **Phase 3 (Universal Backends)** | `#07`, `#08`, `#47` |
| **Phase 4 (GPU & Accelerators)** | `#13`, `#16` (OpenVINO mTLS), `#18`, `#19` |
| **Phase 5 (AI Engine)** | `#34`, `#35`, `#36`, `#38` |
| **Phase 6 (Ecosystem)** | `#39`, `#41`, `#42`, `#43`, `#44` |
| **Phase 7 (v1.0 GA)** | `#01`, `#11`, `#17`, `#43`, `#44`, `#47` (cross-platform qualified) |
| **Post-v1.0 Extension Charter** *(v1.0-д зөвхөн цэвэр C ABI / `mn pkg` / FFI hook үлдээж, компиляторын цөмд хүчээр чихэхгүй)* | `#09` (Autotuning), `#10` (AI-guided opt), `#14` (Low-latency RTOS), `#20` (FPGA), `#21` (Embedded), `#22` (OS Dev), `#23` (Web), `#24` (Mobile), `#25` (Desktop), `#26` (Game), `#27` (Cloud), `#28` (DB), `#30` (Finance), `#32` (Robotics), `#33` (Quantum), `#40` (Legacy Migration), `#48` (19-product ecosystem), `#49` (Proprietary-named tech) |

*(Шалгалт: `01`–`50` бүх 50 дугаар бүрэн хамрагдсан, орхигдсон чиглэл **0**!)*

---

## 6. Өглөө Шууд Эхлүүлэх Эхний 3 Спринт (Quick-Start, Бүгд `[HOST-VERIFIABLE NOW]`)

### Спринт #1 (1–2 өдөр): SBOM Засах, `mn repl` Засах, `data/*.mn` & Doc Truth Цэгцлэл
1. `python3 scripts/release/inventory.py` ажиллуулан `release/SBOM.spdx.json` шинэчилж `python3 scripts/release/check_sbom.py` **`EXIT=0`** болгох.
2. `crates/mn-cli/src/main.rs:754-845` дотор `mn repl` нь `fn`/`struct`/`enum`/`import`-ийг `defs`-д хадгалахдаа хоосон `fn main() {}` нэмж шалгадаг болгох (+ regression тест `crates/mn-cli/tests/cli.rs`).
3. `tools/cuda/README.md` болон `data/*.mn` (17 MiB, эвдэрсэн checksum) ба `README.md` / `EXPANSION_V3_MATRIX.md`-ийн зөрүүг цэгцэлж `docs/archive/` үүсгэх.
- **Шалгах команд:** `python3 scripts/release/check_sbom.py && cargo test -p mn-cli --locked`

### Спринт #2 (3–5 өдөр): `Stmt::Spawn` Залруулга, `kernel.rs` Үнэн Төлөв & Rust VM Хурдасгал
1. `crates/mn-core/src/engine/hir.rs`, `checker.rs:676-685`, `machine/lower.rs`, `execute.rs`: `Stmt::Spawn`-ийг `End::If(true, ...)`-ээс салгаж `End::Spawn` зангилаатай болгох; `spawn` нь opt-in OS thread (`std::thread::scope`) горим ба deterministic горимыг аль алийг нь тод дэмжинэ.
2. `crates/mn-core/src/engine/kernel.rs`: no-op `tile_buf[tid] = tile_buf[tid];` мөрийг арилгаж, бодит `x` буфер унших/бичих хүчинтэй WGSL kernel болон `simd.rs`-д холбогдсон CPU tile loop болгон өргөтгөх.
3. `mn` Rust VM (`execute.rs`) дээр `fib(22)` (`37.52 ms`) яагаад AST interpreter (`27.40 ms`)-ээс удаан байгааг профиллерээр олж (slot/frame alloc overhead) сайжруулах.
- **Шалгах команд:** `cargo test --workspace --locked && cargo run --release -p mn-cli -- kernel-ir examples/universal/05_ai_compute_en.mn`

### Спринт #3 (1 долоо хоног): `selfhost/src/` ↔ `mn-core` Синтакс Нэгтгэлийн Эхний Давалгаа
1. `selfhost/src/unicode.mn`, `lexer.mn`, `parser.mn` дээр эхлээд **Universal Stage 1** (`|>`, `0x`/`0b`, `match_bits`, `Option`/`Result` sugar) болон **Stage 2** (`comptime`, `requires`/`ensures`) түлхүүр үг/parser нэмэх.
2. `crates/mn-core/tests/selfhost_qualification.rs` дотор `examples/universal/01_cli_bitslice_en.mn` ба `02_contracts_en.mn`-ийг `stage3_mn` дээр `mn-core`-той яг ижил гаралттай шалгаж нэмэх.
3. Stage-0 → Stage-1 → Stage-2 → Stage-3 3-way fixed point-ийг баталгаажуулах.
- **Шалгах команд:** `timeout 120s bash selfhost/verify_independence.sh && env -i target/selfhost/stage3_mn run examples/universal/01_cli_bitslice_en.mn`
