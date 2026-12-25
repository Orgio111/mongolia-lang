# `mongolia-lang` (`.mn`) `v1.0.0` — Өглөөний Нэгдсэн Тайлан

## 1. Ерөнхий төлөв (`Phase 1–6`)

Бүх 6 үе шат (`Phase 1–6`) болон эхний аудит (`Step 0`) бүрэн хэрэгжиж, автомат шалгалтаар баталгаажин `feat/mn-v1-overnight` салбарт хадгалагдсан (`main` салбар `ddcfc08` дээр хөндөгдөөгүй хэвээр). Ажлын модонд `todo!()` болон `unimplemented!()` дутуу код байхгүй (`0`).

| Үе шат | Төлөв | `git commit` | Гол агуулга |
|---|---|---|---|
| `Step 0` | Бүрэн биелсэн | `f365c45` | Репозитори ба орчны аудит (`docs/ENV_AUDIT.md`, `docs/ISSUES.md`, `PROGRESS.md`) |
| `Phase 1` | Бүрэн биелсэн | `ea820d6` | Өөрийгөө хөрвүүлэх тогтворжилт (`bootstrap/rust/`, `self-update`, `clean_room_build.sh`, `test_no_cargo_env.sh`) |
| `Phase 2` | Бүрэн биелсэн | `54bacfa` | Түгээмэл хөрвүүлэгч (`crates/mn-ir`, `HIR/SSA/TIR`, `LLVM/MLIR`, `AOT`, `W^X JIT`, `PAL`, `AVX2+FMA/NEON SIMD`) |
| `Phase 3` | Бүрэн биелсэн | `8263f68` | `GPU` гүйцэтгэл (`crates/mn-gpu`, тогтвортой санах ойн сан, `PTX 8.0` Tensor Core, 6 буцах урсгалын цөм, `AdamW`, `CUDA`/`Vulkan`/`WebGPU`) |
| `Phase 4` | Бүрэн биелсэн | `daf93b6` | Хиймэл оюуны хөдөлгүүр (`crates/mn-ai`, `TrainingGraph`, `Transformer`, `LoRA/QLoRA`, `BitNet 1.58`, `Paged KV cache`, `SQNR/KD`, `TCP DDP`) |
| `Phase 5` | Бүрэн биелсэн | `8f18751` | Экосистем (`crates/mn-pkg`, цэвэр Rust `SHA-256/512` + `HMAC-SHA256` + `Ed25519`, 7 шинэ `std` модуль, `mn-lsp`/`mn-dap`, хоёр чиглэлт `C FFI`, `SDK`, `SBOM`) |
| `Phase 6` | Бүрэн биелсэн | `51c05ea` | `v1.0.0` баталгаажуулалт (`docs/SPEC_v1.0.md`, `docs/COMPATIBILITY.md`, `tests/conformance_v1/` 26 тест, гарын үсэгтэй релиз багцлагч, `scripts/qualify_v1.sh`, баримт бичгүүд) |

---

## 2. Үе шат бүрээр бодитоор хэрэгжүүлсэн зүйлс

- **1-р үе шат (`ea820d6`):** `bootstrap/rust/README.md`, `bootstrap/rust/stage0.toml`, `scripts/build_stage0.sh` файлуудаар `Stage-0` эх хөрвүүлэгчийг тусгаарласан. `selfhost/src/main.mn` болон `crates/mn-cli/src/main.rs` дээр `\x7fELF` шалгалттай `self-update` дэд команд нэмсэн. `scripts/clean_room_build.sh`, `scripts/install.sh`, `scripts/test_no_cargo_env.sh` скриптүүдийг бүтээж баталгаажуулсан.
- **2-р үе шат (`54bacfa`):** `crates/mn-ir` (гадаад crates.io хамааралгүй) crate үүсгэж `HIR` хоёр талын хөрвүүлэлт, `CFG/Phi SSA` + Cooper-Harvey-Kennedy dominator, `Tensor IR`, төрөл/хэлбэр/төхөөрөмжийн шалгагч, `LLVM IR` (5 платформ, `DWARF` мөрийн хүснэгт), олон диалекттай `MLIR`, `Clang 18` `AOT` (`--release`, `--static-lib`, `--shared-lib`, `-g`), `W^X` `x86-64 JIT` (`SHA-256` диск кэштэй), `PAL` (`mn_ir::pal`), мөн `crates/mn-core/src/simd.rs` дотор `AVX2+FMA`/`NEON` вектор цөмүүд нэмсэн. `.github/workflows/qualify.yml` болон `tests/runtime_qual/README.md` нэмсэн.
- **3-р үе шат (`8263f68`):** `crates/mn-gpu` (`#![forbid(unsafe_code)]`) болон `tools/cuda/v1_tensor_core.cu` бүтээсэн. Тогтвортой `DeviceMemoryPool` кэш сан, `GpuResidentTrainer`, `PTX 8.0` Tensor Core `BF16`/`FP16`/`TF32` `MMA` цөмүүд (fused epilogue-той), `matmul`, `rmsnorm`, `rope`, `flash_causal_attention`, `swiglu`, `fused_cross_entropy` буцах урсгалын 6 цөм, `AdamW` оновчлогч (`wd_mask`, `L2` тайралт), `docs/GPU_CAPABILITY_CONTRACT.md`, `CUDA`/`Vulkan` (`SPIR-V 1.5` `0x07230203`)/`WebGPU` (`WGSL`) хэрэгжилт, `benchmarks/gpu/` тайлангуудыг нэмсэн.
- **4-р үе шат (`daf93b6`):** `crates/mn-ai`, `tools/cuda/bitnet158.cu`, болон `std/ai/{lora,bitnet,kv_cache}.mn` модулиудыг нэмж, `mn ai {train-demo,bitnet-bench,ddp-verify}` командуудыг холбосон. Нэгдсэн `TrainingGraph`, `pre-norm Transformer` (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`, weight tying, activation checkpointing), `LoRA`/`rsLoRA`/`QLoRA NF4`, мөрөөр багцалсан `5-trit/byte` `BitNet 1.58`, `Paged KV cache` (`PAGE_TOKENS=16`), `PTQ/QAT SQNR` ба `Knowledge Distillation`, атом `SHA-256` чекпойнт, 4-зангилаат `TCP Ring-AllReduce DDP` зэргийг хэрэгжүүлсэн.
- **5-р үе шат (`8f18751`):** `crates/mn-core/src/crypto.rs` цэвэр Rust криптограф (`FIPS 180-4 SHA-256/512`, `RFC 2104 HMAC-SHA256`, `RFC 8032 Ed25519`), `std/{crypto,collections_ring,utf8,path,thread,channel,test}.mn` хос бичгийн модулиуд (`std/core.mn` ба `std/math.mn` `MNBC v8` хэлбэрээр хөндөгдөөгүй), `crates/mn-pkg` багц менежер (`mn.toml`, `mn.lock`, `SemVer`, `workspace`, дотоод `registry`, `git`/`path` хамаарал, `Ed25519` гарын үсэг), `mn-lsp` шинэчлэлтүүд (нарийн `Tensor` хэлбэрийн hover, `documentSymbol`, англи/монгол completion), `crates/mn-lsp/src/bin/mn-dap.rs` `DAP` дибаггер, `#[repr(C)]` ба `mn_slice_u8_t`/`mn_slice_i64_t` бүхий хоёр чиглэлт `C FFI`, `crates/mn-cli/src/ecosystem.rs` (`mn pkg`, `mn lint`, `mn doc`, `mn bench`, `mn profile`, `mn release`), `editors/vscode/`, `llms.txt`, `SKILL.md`, `SECURITY.md` зэргийг нэмсэн.
- **6-р үе шат (`51c05ea`):** `Cargo.toml`, `Cargo.lock`, `selfhost/mn.toml`, `selfhost/src/main.mn`, `crates/mn-core/tests/selfhost_qualification.rs`, `crates/mn-ffi/src/wit_gen.rs`, `VERSIONING.md`, `SPEC.md`-ийг `1.0.0` хувилбар руу зэрэг шинэчилж, `release/SBOM.spdx.json` ба `release/SBOM.cdx.json` үүсгэсэн. `docs/SPEC_v1.0.md`, `docs/COMPATIBILITY.md`, `docs/DECISIONS.md` (`D-010`), `tests/conformance_v1/` (26 алтан тест), `crates/mn-cli/tests/conformance_v1.rs`, `.github/workflows/release.yml`, `scripts/release/build_v1_release.py`, `scripts/qualify_v1.sh`, `scripts/verify_doc_snippets.py`, `README.md`, `CHANGELOG.md`, `docs/{GETTING_STARTED,COMPILER_ARCHITECTURE,GPU_GUIDE,AI_ENGINE_GUIDE,ECOSYSTEM_GUIDE,RELEASE_NOTES_v1.0}.md` файлуудыг бүтээж баталгаажуулсан.

---

## 3. Шалгалт, тест ба бенчмаркийн бодит үр дүн

- **Өөрийгөө хөрвүүлэх тогтмол цэг (`v1.0.0`, `scripts/clean_room_build.sh`):**
  - `Stage-1 == Stage-2 == Stage-3 == Build A == Build B`: `3718d372ddf67bc54747f94c2f9c6b086dcdf3961e10f7bb59abc75326fd1305` (`1,347,560` байт, статик `zero-libc ELF64 x86-64`, `mn 1.0.0 (self-hosted)`).
  - `selfhost/verify_independence.sh`: 5 талын тэнцэл, `Node.js WASM32` (`207` байт, `fib(12)=144`, `sum_to(100)=5050`), `native_fib30: 0.0087s`, `native_sum1m: 0.0046s`, `native_mm4x4_1k: 0.0022s`, 13 хөрвүүлэлтийн + 4 ажиллах үеийн сөрөг тест бүгд давсан.
- **`Cargo`-гүй орчны тест (`scripts/test_no_cargo_env.sh`):** `PATH`-аас `cargo` болон `rustc`-ийг бүрэн хассан орчинд суулгалт, хос бичгийн `ELF64` хөрвүүлэлт/ажиллагаа, `mn self-update` (`UPDATED`), олон файлт төслийн угсралт бүгд давсан.
- **Хөрвүүлэгчийн хурд ба `CPU SIMD` (`benchmarks/V1_QUALIFICATION.md`):**
  - `fib(15)` профайл: `lex=98 us`, `parse=123 us`, `check=22 us`, `ir=22 us`, `compile=54 us`, `vm=724 us`, `MNBC=519 B`.
  - `fib(15)` бенчмарк (`20` удаа): `min=0.5469 ms`, `mean=0.5909 ms`, `1692.43 ops/s`.
  - `128x128x128 f32 GEMM` (`phase2_simd` release): `scalar=0.453 ms -> avx2+fma=0.296 ms` (`1.53x`; `gpu_suite` дотор `1.63x`, `21.85 GFLOPS/s`).
  - 5 платформын объект толгой: `ELF64 x86_64`, `ELF64 AArch64`, `COFF x86_64`, `Mach-O 64 x86_64`, `Mach-O 64 ARM64` бүгд баталгаажсан.
- **`GPU` (`mn-gpu`):** 1-р алхмын дараа шинэ санах ойн хуваарилалт `0` (`slab_reuses=10`, `arena_peak_bytes=19712`, `0.0307 ms/алхам`, `h2d=20`, `d2h=5`); 6 буцах урсгалын цөм `CPU f64` төгсгөлөг ялгавартай таарсан; `CUDA == Vulkan == WebGPU` үр дүн таарсан.
- **Хиймэл оюуны хөдөлгүүр (`mn-ai`):**
  - `Transformer` (`60` алхам, `12` токен): алдагдал `3.6434 -> 0.0002`, activation checkpointing санах ой `15104 -> 1024` байт. (`40` алхмын CLI демо: `3.5445 -> 0.0006`).
  - `LoRA`/`rsLoRA`: жин нэгтгэлийн зөрүү `< 1e-4`; `QLoRA NF4`: `7.74x` шахалт, алдагдал `1.0725 -> 0.9911`.
  - `BitNet 1.58` (`128x256`, `5-trit/byte`): `BF16=65536 B`, `4-trit=8704 B`, `5-trit=7168 B` (`9.14x` бага), `bf16=0.433 ms` vs `avx2_ternary=0.185 ms` (`ai_suite` дотор `0.412 ms` vs `0.174 ms`).
  - `Paged KV cache` (`PAGE_TOKENS=16`, `FP32/BF16/INT8`): хуудасны зааг давах бүрт бүтэн урагш тооцоололтой яг таарсан.
  - `INT8` квантчлал `SQNR=50.53 dB`; нэрэлтийн (`Distillation`) багшийн `KL`: `0.8375 -> 0.2274`.
  - Атом `SHA-256` чекпойнт бит-бүрчлэн үргэлжлүүлэлт ба 4-зангилаат `TCP Ring-AllReduce DDP` (`mean=[2.5, 5.0, 7.5, 10.0]`) баталгаажсан.
- **Экосистем, `FFI`, `LSP/DAP` ба Нийцлийн сан:**
  - `conformance_v1`: `20` эерэг + `6` сөрөг тест `interpreter` болон `VM` хоёр дээр `100%` давсан (`0.36s`).
  - Хоёр чиглэлт `C <-> .mn` динамик сан (`libmnmath.so` -> `49`, `libchost.so` -> `42`) болон `#[repr(C)]` толгой `gcc -std=c99 -Wall -Werror` давсан.
  - `mn-lsp` (`6/6`), `mn-dap` (`stdio` брейкпойнт, алхам, хувьсагч), `DWARF .debug_line` (`readelf`), `mn-pkg` (`Ed25519` гарын үсэг ба эвдрэл илрүүлэлт), `check_sbom.py` (`32` багц, `44` мэдэгдэл — `"Production identities and archive digests agree"`).
- **`v1.0.0` Релизийн давхар угсралтын давтагдах чанар (`SOURCE_DATE_EPOCH=1700000000`):**
  - `build_A == build_B`: `True`, `Ed25519` гарын үсэг баталгаажсан: `True`.
  - `mn-1.0.0-x86_64-unknown-linux-gnu.tar.gz`: `4,715,515` байт, `SHA-256`: `b15d3f1f5f43b541a1a9a1a4eb797695460a0a08445df4b5eafaf49b08f7c35b`.
  - `mn-1.0.0-x86_64-unknown-linux-gnu.zip`: `4,759,271` байт, `SHA-256`: `cd6eefef04a36ecacd890ca1932173f78b32e0e9b3ed22deb4dba3889ba0992d`.
- **Код чанар ба баримт бичгийн шалгалт:**
  - `cargo fmt --all -- --check`: `0` зөрүү.
  - `cargo clippy --workspace --all-targets --offline -- -D warnings`: `0` анхааруулга.
  - `cargo test --workspace --offline`: бүх crate `100%` давсан (`mn-train`: `99` давсан, `CUDA worker` шаарддаг `5` тест алгассан).
  - `scripts/verify_doc_snippets.py`: `11/11` `mn` жишээ код `mn check` давсан.

---

## 4. Төхөөрөмж ба орчны бодит хязгаарлалтууд (`docs/ISSUES.md`)

- Энэхүү үүлэн `Ubuntu 24.04 x86_64` орчинд физик `NVIDIA`/`Vulkan` `GPU` (`/dev/nvidia*`, `/dev/dri*`), `nvidia-smi`, `nvcc`, `nsys`, `ncu`, `vulkaninfo` байхгүй тул бодит техник хангамжийн `TFLOPS` болон `Nsight` тоолуур хэмжээгүй; харин `PTX 8.0`/`SPIR-V 1.5`/`WGSL` гаргалт ба валидатор, `CPU f64` төгсгөлөг ялгавартай бүх 6 буцах цөмийн нарийвчлал, мөн `CUDA == Vulkan == WebGPU` гэрээний тестүүдээр баталгаажуулсан (`mn-train` доторх `MN_CUDA_WORKER` шаарддаг 5 тест алгасагдсан).
- Бие даасан `llvm-config`, `opt`, `llc`, `mlir-opt`, `wasm-tools`, `qemu-aarch64`, `minisign`, `cosign` багажууд суугаагүй тул `Clang 18` (`-x ir --target=...`), `Node.js v22` `WASM32`, болон цэвэр Rust `RFC 8032 Ed25519` (`mn release sign/verify`) ашигласан.
- Физик `Windows`, `macOS`, `ARM64` хост байхгүй тул тэдгээрийн объект толгой (`ELF64 AArch64`, `COFF`, `Mach-O 64`), `PAL` гэрээ болон `.github/workflows/{qualify,release}.yml` CI матрицаар шалгасан.
- Офлайн `/opt/cargo/registry/cache` дотор `fuzz/` дэд төслийн `libfuzzer-sys` байхгүй тул `scripts/release/inventory.py` скриптэд `--root-only` сонголт нэмж үндсэн `Cargo.lock`-оос `release/SBOM.spdx.json`-ийг яг үнэн зөвөөр үүсгэн `check_sbom.py`-ээр баталгаажуулсан.

---

## 5. Өглөө сэрээд шууд шалгах командууд

```bash
git log --oneline main..HEAD
cargo test --workspace --offline
bash selfhost/verify_independence.sh
bash scripts/clean_room_build.sh
bash scripts/test_no_cargo_env.sh
bash scripts/qualify_v1.sh
python3 scripts/verify_doc_snippets.py
```
