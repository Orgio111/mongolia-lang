# 01. Репозиторийн Бүрэн Аудит (`mongolia-lang` · `0.4.0-dev.3`)

**Аудит хийгдсэн огноо:** 2026-12-26 (UTC)  
**Шалгагдсан commit:** `ddcfc08f8caf5ff0aa203f7571d7be4fe0c70bef` (`main` салбар)  
**Аудитын горим:** Өөрчлөлтгүй (Non-destructive), баримт-нотлолгоонд суурилсан (Evidence-first) — эх код, `Cargo.toml`, `.mn` файл, тест, git түүхэд огт өөрчлөлт хийгээгүй.  
**Хэлний тэмдэглэл:** Бүх лог нотолгоонууд `docs/audit/logs/` дотор хадгалагдсан.

---

## 0. Хост Орчин ба Суугдсан Хэрэгслүүд (`docs/audit/logs/00_host_env.log`)

| Үзүүлэлт | Бодит хэмжилт / Төлөв |
|---|---|
| Үйлдлийн систем / Цөм | Linux x86_64 (`Ubuntu 24.04`), kernel `6.18.65` |
| CPU | 4 × `Intel(R) Xeon(R) CPU @ 2.00GHz` (`1` socket, `4` cores, `1` thread/core, L3 `38.5 MiB`) |
| CPU SIMD flags | `sse2`, `sse4_1`, `sse4_2`, `avx`, `avx2`, `fma`, `f16c`, `avx512f/dq/cd/bw/vl` (**`avx_vnni` байхгүй**) |
| RAM / Диск | `15 GiB` RAM (сул `15 GiB`), `8.0 GiB` swap (`0 B` ашигласан), `85 GiB` сул диск |
| GPU | **Байхгүй** (`nvidia-smi: NOT FOUND`) |
| Rust toolchain | `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0 (3acc79c0c 2026-11-05)` |
| C / C++ компилятор | `gcc 13.3.0`, `g++ 13.3.0`, `clang 18.1.3` |
| Python / Node | `python3 3.12.16` (`unittest`, `ctypes`, `json` бий; **`pytest`, `numpy`, `torch`, `wgpu` байхгүй**), `node v22.23.5` |
| Дутуу хэрэгслүүд | `llvm-config`, `llvm-config-19`, `mlir-opt`, `mlir-translate`, `nvcc`, `nsys`, `ncu`, `vulkaninfo`, `wasm-tools`, `wasmtime` — **бүгд суугдаагүй** |

> **Анхаар:** Энэ машин CPU-only Linux x86_64 орчин тул CUDA, Vulkan, WebGPU, OpenVINO SDK, LLVM/MLIR 19.1.7, Windows/macOS/ARM64 ажиллуулалтыг **шууд батлах боломжгүй (`BLOCKED`)**. Гэхдээ бүх код, алдааны хариу,fallback байгаа эсэхийг бодитоор ажиллуулж шалгасан.

---

## 1. Репозиторийн Бүтэц ба 4 Архитектурын Давхарга (`docs/audit/logs/01_static_scan.log`)

Репозиторид нийт **1,204** хянагддаг файл (`git ls-files`) байна: **330** `.md` файл (үүнээс **291** нь root хавтсанд!), **130** `.mn` файл, **148** `.rs` файл, **89** `.py` файл, **17** `.c/.cpp/.h/.cu/.ptx` файл.

Шалгалтаар `main` салбар дээр **хоорондоо бүрэн нэгтгэгдээгүй 4 өөр давхарга** зэрэгцэн оршиж байгааг тогтоов:
1. **Үндсэн Rust workspace (`Cargo.toml`, `0.4.0-dev.3`):** 8 гишүүн crate (`mn-core`, `mn-verify`, `mn-ffi`, `mn-cache`, `mn-cli`, `mn-train` — `default-members`; дээр нь `mn-backend-openvino`, `mn-lsp`).
2. **Бие даасан Self-hosted `.mn` компилятор (`selfhost/src/*.mn`, 16 файл, 13,296 мөр):** U01–U20 хүрээнд бүтээгдсэн, `env -i` орчинд zero-libc статик ELF64 үүсгэдэг. Гэвч Rust `mn-core`-ийн Universal Stage 1–4 болон Phase 14 AD синтаксыг **огт дэмждэггүй**!
3. **Хуучирсан S02 bootstrap (`bootstrap/mn/*.mn`, 10 файл, 5,075 мөр + `bootstrap/runtime/mn_runtime.{c,h}`):** C код гаргадаг анхны демо (`crates/mn-core/tests/s02.rs`-ээр тест хийгддэг).
4. **Тусдаа OMNI-PEB / Rust AVX2 давхарга (`rust_core/Cargo.toml` `omni_rust_core v0.1.0`, `omni_peb/*.py` 14 файл, `mn_dsl/*.py` 2 файл):** Root `Cargo.toml`-д ороогүй тусдаа workspace; Python тестүүд нь `pytest`/`numpy`/`torch` шаарддаг.

### Дотоод Crate Хамаарлын Граф
```text
mn-core  (deps: unicode-ident, unicode-normalization, unicode-script, bytemuck; optional feature: mlir)
 ├── mn-verify  (0 external deps)
 ├── mn-ffi     (0 external deps)
 ├── mn-cache   (0 external deps)
 ├── mn-cli     (depends on: mn-core, mn-verify, mn-ffi, mn-cache; optional feature: mlir)
 ├── mn-train   (0 external deps; standalone bin)
 └── mn-lsp     (deps: crossbeam-channel, serde_json, lsp-server; bins: mn-lsp, mn-debug)
mn-backend-openvino (0 deps without `sdk`; build.rs requires OPENVINO_ROOT with `--features sdk`)
--- Тусдаа workspace-ууд ---
rust_core (omni_rust_core v0.1.0; 0 external deps; cdylib + rlib + bin)
fuzz      (mn-fuzz v0.0.0; libfuzzer-sys -> mn-core[mlir])
```

---

## 2. Хүснэгт 1: Crates ба Rust Модулиуд (Бодитоор ажиллаж буй vs Зөвхөн бичигдсэн / Дутуу / Гацсан)

| Crate / Sub-workspace | Үүрэг | LOC (`src` / `tests`) | Эмхэтгэл (`cargo check`) | Тест (`Pass / Fail / Ignored`) | `#[ignore]` / `allow(dead_code)` / `todo!` | Дүгнэлт | Бодит нотолгоо (Файл + Команд + Лог) |
|---|---|---:|---|---|---|---|---|
| **`mn-core`** | Frontend (lexer/parser/format/comptime), checker/HIR, AST interpreter, MNBC v1..18 VM, AD, SIMD, hardware detect, `model_format`, `kernel.rs`, `device.rs`, `resident.rs`, optional MLIR | 22,425 / 7,755 | `PASS` (default & `--features mlir`) | Default: **`333 / 0 / 30`**<br>MLIR: **`336 / 0 / 31`** | 31 / 17 / 0 | **`PARTIAL`** (цөм WORKING, зарим дэд модуль дутуу/stub) | `02_cargo_check.log` (`EXIT=0`), `03_cargo_test.log` (`EXIT=0`). **Анхаар:** `kernel.rs` (83 мөр) нь no-op WGSL текст загвар; `shape.rs` (23 мөр) unused stub enum; `checker.rs:676-685` `Stmt::Spawn`-ийг `if true { ... }` болгон буулгадаг; 27 ignored тест нь CUDA/MNG3 worker, 3 нь timing probe, 1 нь MLIR. |
| **`mn-verify`** | Pure-Rust `i128` интервал гэрээний баталгаажуулагч (`requires`/`ensures`), bounds-check арилгалт | 829 / 127 | `PASS` | **`3 / 0 / 0`** | 0 / 0 / 0 | **`WORKING`** (хязгаарлагдмал хүрээнд) | `#![forbid(unsafe_code)]`, 0 external dep. `04_cli_probe.log`: `mn verify-contracts examples/universal/02_contracts_en.mn` → `OK: functions=3 contracts=6 eliminated_bounds_checks=1` (`EXIT=0`). (Z3/SMT биш, зөвхөн `i128` интервал; үл мэдэгдэх утга дээр консерватив `TOP_I64`.) |
| **`mn-ffi`** | Polyglot bindgen (`.h`, `_abi.c`, `.wit`, `.wasm` binary, `.mjs`, `.py` ctypes, `_bindings.rs`) | 1,075 / 238 | `PASS` | **`4 / 0 / 0`** | 0 / 0 / 0 | **`PARTIAL`** | `#![forbid(unsafe_code)]`. `04_cli_probe.log`: `bindgen --all` 7 файл бодитоор үүсгэсэн (`EXIT=0`). `tests/interop.rs` 4/4 `gcc`/`node`/`python3`/`rustc` тест давсан. Хязгаарлалт: жинхэнэ runtime `.so`/`.dll` динамик дуудалт `.mn` VM-д байхгүй, Python гүүр нь allowlist-тэй subprocess (`invoke_python`). |
| **`mn-cache`** | Pure-Rust FIPS 180-4 SHA-256 + span-гүй canonical HIR content-addressed диск кэш | 230 / 103 | `PASS` | **`3 / 0 / 0`** | 0 / 0 / 0 | **`WORKING`** | `#![forbid(unsafe_code)]`. `04_cli_probe.log`: EN (`bs_en.mn`) → `cache miss 9b355b...`, MN (`bs_mn.mn`) → `cache hit 9b355b...` (`entries=1 bytes=3014`, `EXIT=0`). `05_mn_sources_run.log`: бүх 5 universal хос ижил SHA-256 өгсөн. |
| **`mn-cli`** | Үндсэн `mn` CLI (`run`, `build`, `compile`, `bootstrap`, `exec`, `verify`, `disasm`, `check`, `test`, `fmt`, `verify-contracts`, `bindgen`, `cache`, `kernel-ir`, `hardware`, `ai`, `init`, `repl`; optional `emit-mlir`, `--target cpu`) | 1,798 / 449 | `PASS` (default & `--features mlir`) | Default: **`22 / 0 / 0`**<br>MLIR: **`24 / 0 / 0`** | 0 / 0 / 0 | **`PARTIAL`** | `#![forbid(unsafe_code)]` (`native/runtime.rs`-д 1 `unsafe` FFI call бий). `lint`, `doc`, `pkg`, `lsp`, `debug`, `bench`, `ai train` → **`EXIT=2` (`Unsupported command`)**. `mn repl` нь `fn sq(...)` бичихэд `E_MAIN` өгч `defs`-ээ хаядаг (`04_cli_probe.log`). `emit-mlir` болон `--target cpu` нь `mlir-opt-19` байхгүй тул **`EXIT=2`**. |
| **`mn-train`** | CPU сургалт (`train`/`resume`/`eval`/`inspect`, `nexus-*`, `nano-*`, `bitlm`, `adapter`, `head-adapter`, `distill`, `packed`, `quantize`/`qat`/`sft`, `estimate`/`plan`/`qualify`) | 10,198 / 0 | `PASS` | **`99 / 0 / 5`** | 5 / 5 / 0 | **`PARTIAL`** (CPU сургалт WORKING, ихэнх модулиуд жижиг демо/туршилт) | `#![forbid(unsafe_code)]`. `04_cli_probe.log`: `estimate`, `plan`, `train` (`loss=0.439`), `nano-train --size smoke` (`params=36936`), `bitlm train` (`264` анги), `adapter train lora` (`EXIT=0`), `adapter train nf4` (`EXIT=0`). **Бодит хязгаарлалт:** `model.rs` VM замд batch бүрт `.mn` текст код дахин үүсгэдэг; `posttrain.rs` нь 11-параметрийн жижиг загвар; `adapter.rs` нь хаалттай демо; `scheduler.rs` нь *зөвхөн төлөвлөгч (planning only)*; 5 ignored тест нь CUDA шаарддаг. |
| **`mn-lsp`** | Хоёр тусдаа бинар: `mn-lsp` (LSP JSON-RPC сервер) ба `mn-debug` (CLI line-stepper) | 829 / 0 | `PASS` | **`4 / 0 / 0`** | 0 / 0 / 0 | **`PARTIAL`** | `#![forbid(unsafe_code)]`. `mn-lsp` нь `scripts/phase22_protocol.py`-ийн UTF-8/UTF-16 протокол тестийг `EXIT=0` давсан (`04_cli_probe_extra.log`), гэхдээ single-file анализтай, workspace/multi-file index хязгаарлагдмал. **`mn-debug` (`src/bin/mn-debug.rs`, 79 мөр) нь DAP JSON-RPC сервер биш** — зөвхөн stdin-ээр `s \| c \| b LINE \| v` уншдаг энгийн stepper (`04_cli_probe.log`). |
| **`mn-backend-openvino`** | OpenVINO C API adapter (`mn-infer` бинар `--features sdk`-тэй) | 1,074 / 104 | Default: `PASS`<br>`--features sdk`: **`FAIL (EXIT=101)`** | Default: **`0 / 0 / 0`** | 1 / 0 / 0 | **`WRITTEN-ONLY / BLOCKED`** | SDK-гүй default build нь **хоосон crate** (`crates/mn-backend-openvino/src/lib.rs`, 7 мөр). `--features sdk` нь `OPENVINO_ROOT` тохируулагдаагүй тул `build.rs` дээр **`EXIT=101`** алдаа өгч унасан (`02_cargo_check.log`). |
| **`rust_core` (`omni_rust_core`)** *(тусдаа workspace)* | Zero-dep AVX2 SyncSlot, Delta-Tile, `.oslot`, 1.58-bit ternary `matmul` C ABI (`cdylib`/`rlib`/`bin`) | 1,701 / 0 | `PASS` | **`9 / 0 / 0`** | 0 / 0 / 0 | **`WORKING` (тусгаарлагдсан)** | Root workspace-д ороогүй тул `mn-core`/`mn-train`-тэй **холбогдоогүй**. `rust_core/target/release/libomni_rust_core.so` (`430K`) амжилттай бүтэж, 4 C ABI тэмдэгт (`omni_syncslot_encode`, `omni_syncslot_decode`, `omni_delta_tile_diff`, `omni_ternary_matmul_f32`) `ctypes`-аар харагдсан (`08_benchmarks.log`). |
| **`fuzz` (`mn-fuzz`)** *(тусдаа workspace)* | `libfuzzer-sys` 5 target (`lexer`, `parser`, `runtime`, `bytecode`, `project`) | 107 / 0 | `PASS` (`cargo check`) | N/A (`cargo-fuzz` хэрэгсэл шаардана) | 0 / 0 / 0 | **`PARTIAL`** (эмхэтгэгддэг, энэ хост дээр fuzz run хийгдээгүй) | `02_cargo_check.log`: `EXIT_CODE_FUZZ=0`. |

**Нийт workspace тестийн дүн (`03_cargo_test.log`):**
- `cargo test --workspace --no-fail-fast --locked` → **`468 passed, 0 failed, 35 ignored` (`EXIT=0`)**
- `cargo test -p mn-core -p mn-cli --features mlir --no-fail-fast --locked` → **`360 passed, 0 failed, 31 ignored` (`EXIT=0`)** (default-тай харьцуулахад +5 нэмэлт MLIR/native тест, +1 ignored тест)
- `cargo test --manifest-path rust_core/Cargo.toml --no-fail-fast --locked` → **`9 passed, 0 failed, 0 ignored` (`EXIT=0`)**

**`unsafe` кодын аудит (`01_static_scan.log`):** 6 crate болон `mn-debug` `#![forbid(unsafe_code)]` хамгаалалттай. `unsafe` хэрэглээ зөвхөн `crates/mn-core/src/simd.rs` (AVX2/FMA/VNNI intrinsics), `crates/mn-cli/src/native/runtime.rs` (1 FFI call), `crates/mn-backend-openvino/src/runtime.rs` (`sdk` feature), `rust_core/src/{ternary,syncslot,delta_tile,ffi}.rs` дотор хязгаарлагдсан. `todo!()`, `unimplemented!()`, `TODO`/`FIXME` — **0 олдлоо**. `#[allow(dead_code)]` — **23** (`mn-core`: 18, `mn-train`: 5).

---

## 3. Хүснэгт 2: `.mn` Эх Файлуудын Тооллого ба Бодит Шалгалт (`01_static_scan.log`, `05_mn_sources_run.log`)

Нийт **130** `.mn` файл байна (давхардалгүй яг тооллого):

| Бүлэг | Файлын тоо | Нийт мөр (LOC) | Бодит төлөв / Ажиллагаа | Дүгнэлт |
|---|---:|---:|---|---|
| **`selfhost/src/*.mn`** | 16 | 13,296 | U01–U20 бие даасан компилятор (UTF-8/NFC/TR39, lexer, parser, sema, MIR/SSA, opt, MNBC, MNVM, x86-64/AArch64/WASM32 codegen, zero-libc ELF64 linker, `tools.mn`). **`stage1 == stage2 == stage3` (SHA-256 `bda497b6...`, `1,344,488` байт), `verify_independence.sh` `EXIT=0`**. Гэхдээ Universal Stage 1–4 болон `grad()` синтаксыг **уншиж чадахгүй** (`EXIT=1`, `06_selfhost_bootstrap.log`). | **`PARTIAL` (хязгаарлагдмал дэд олонлог дээр `WORKING`)** |
| **`bootstrap/mn/*.mn`** | 10 | 5,075 | Хуучин S02 RPN/C-emitting демо (`crates/mn-core/tests/s02.rs` 28/28 pass). README нь өөрөө *"bounded demos"* гэж тэмдэглэсэн. | **`RETIRE_STUB` (хуучирсан демо)** |
| **`std/*.mn` (root)** | 12 | 561* | `std/core.mn`, `std/math.mn` (92 мөр: `Square` trait, `pow_i64`, `gcd_i64`, Taylor `sin_approx`/`cos_approx`), `std/net.mn` (59 мөр: IPv4/port/HTTP status parser — жинхэнэ TCP socket биш!), `std/serialization.mn` (86 мөр: LE u32), `std/fs.mn` (18 мөр), `std/device.mn` (21 мөр), `std/random.mn`, `std/time.mn`, `std/nn.mn`. **Нимгэн/загвар файлууд:** `std/tensor.mn` (4 мөр — зөвхөн `2x2` `identity2`/`zeros2`/`ones2`!), `std/hardware.mn` (5 мөр — зөвхөн коммент), `std/sync.mn` (26 мөр — single-thread `Vec<i64>` counter/latch). | **`PARTIAL`** |
| **`std/ai/*.mn`** | 14 | 1,378* | Бүх NEXUS/AI лавлагаа модулиуд: `bitlinear.mn`, `bitlm.mn` (15 мөр), `byte.mn`, `compiler.mn`, `distill.mn`, `global.mn`, `memory.mn`, `nano.mn`, `patcher.mn`, `reflex.mn` (1-D scalar GRU), `router.mn`, `structured.mn` (32 мөр, BAML загвар). **Hardcoded жижиг хэмжээ:** `std/ai/adapter.mn` (16 мөр — `4x4` LoRA), `std/ai/transformer.mn` (104 мөр — яг 3 токен, өргөн 8, 4 толгой). | **`PARTIAL` (reference kernels, production scale биш)** |
| **`examples/` (root, negative, phase13–15, universal)** | 34 | — | `05_mn_sources_run.log`: **27 эерэг файл + 2 phase13 төсөл** бүгд interpreter ба VM дээр **`100% PASS_PARITY`** (`EXIT=0`, ижил гаралт). `examples/negative/` 2 файл хоёулаа `E_SHAPE` (`EXIT=1`, EN & MN) зөв буцаасан. | **`WORKING`** |
| **`benchmarks/data/*.mn`** | 2 | — | `frontend.mn`, `matmul.mn` — хоёулаа `PASS_PARITY` (хоосон гаралттай, бенчмарк fixture). | **`WORKING`** |
| **`mn_dsl/examples/*.mn`** | 2 | — | `omni_nano.mn`, `omni_nano_mn.mn` — хоёулаа `mn run` дээр `EXIT=0` (хоосон гаралт). | **`WORKING`** |
| **`fuzz/seeds/**/*.mn`** | 16 | — | Fuzzing seed корпусын жижиг эх файлууд. | **`WORKING`** |
| **`data/*.mn`** | 20 | бинар | **АНХААР: `.mn` эх код БИШ!** Бүгд `MNMF\x01\x00\x00\x00\x12\x00\x00\x00` толгойтой бинар загварын checkpoint файлууд (`17M` нийт). `mn ai inspect data/rel_smoke.mn` нь **`MNMF: checksum mismatch` (`EXIT=1`)** алдаа өгсөн бол шинээр сургасан `nano_smoke.mn` нь `EXIT=0` уншигдсан (`05_mn_sources_run.log`). | **`BROKEN / MISNAMED` (өргөтгөл буруу, хуучирсан checksum)** |
| **Root / scratch (`fact.mn`, `entry_test/*.mn`, `hello/main.mn`)** | 4 | — | `fact.mn` → `720`, `entry_test/fact.mn` → `720`, `entry_test/hello.mn` → `42`, `hello/main.mn` → `Hello, Mongolia!`. Түр туршилтын файлууд repo-д үлдсэн. | **`WORKING` (хог/scratch)** |

*(Тайлбар: `std/` root ба `std/ai/`-ийн нийт LOC = `1,939` мөр; `wc -l` лог нь анх `std/*.mn` + `std/ai/*.mn`-ийг нэг дор хэвлэсэн.)*

### Хос Хэлний (Монгол Кирилл ↔ Англи) Бодит Шалгалт (`05_mn_sources_run.log`)
- **`mn fmt --to-mn` / `--to-en`:** Бүх 5 `examples/universal/*_{en,mn}.mn` хос дээр алдагдалгүй хөрвүүлэгдээд (`to_mn_eq=YES`, `to_en_eq=YES`) ижил гаралт өгсөн.
- **`mn cache hash` (EN == MN SHA-256 parity):**
  - `01_cli_bitslice`: `9b355ba3af6d80bb81ca7a8f3ae01a33597676584e3f98f030d291888a1cb7f2` (`hash_eq=YES`)
  - `02_contracts`: `89933fc2e95cc48a194f79a3cc0f8239c8eb1e2d6db93d63d207d79fc051427a` (`hash_eq=YES`)
  - `03_polyglot_ffi`: `62d040834cb8651402d8df95ad0197a99fe7e608d4a84dd04886d1e3cfd24f4b` (`hash_eq=YES`)
  - `04_concurrency`: `afa3fbb9781baad92181dd564f72650b8f98675e22182d3d96f1860e0157534d` (`hash_eq=YES`)
  - `05_ai_compute`: `2b97871a25fa095aecbc25a9ab0cea0f8a6d385e672aa3aaa30b424a05404687` (`hash_eq=YES`)
- **Алдааны мессеж (`--lang mn` vs `--lang en` & `--error-format=json`):** `shape_mismatch_mn.mn` дээр `Алдаа[E_SHAPE] 5:12: [2, 3] @ [2, 2]: дотоод хэмжээсүүд 3 ба 2 хоорондоо тохирохгүй` болон хүчинтэй JSON гарсан (`04_cli_probe.log`).
- **Гол зөрүү:** `selfhost/src/` (`stage3_mn`) нь `match_bits`, `comptime fn`, `import "py:math"`, `Channel[i64]`, `@tile(16, 16)`, `grad(...)` зэргийг **бүгдийг нь `Error[E_PARSE]` гэж унагадаг** (`06_selfhost_bootstrap.log`).

---

## 4. Хүснэгт 3: Компиляторын Шугам ба Backend-үүдийн Матриц

| Үе шат / Backend | Хаана байдаг вэ | Бодитоор ажиллаж буй хүрээ | Зөвхөн бичигдсэн / Дутуу / Гацсан хэсэг | Дүгнэлт |
|---|---|---|---|---|
| Lexer (Unicode/NFC/TR39) | `mn-core/src/frontend/lexer.rs` (412 LOC), `selfhost/src/{unicode,lexer}.mn` | UTF-8, NFC, Монгол Кирилл `Ө/ө/Ү/ү`, TR39 confusable илрүүлэлт, EN/MN түлхүүр үгс | Хоёр тусдаа lexer-ийн түлхүүр үгийн багц зөрсөн | **`WORKING` (хос компилятор зөрүүтэй)** |
| Parser & Formatter | `mn-core/src/frontend/{parser,format}.rs`, `selfhost/src/parser.mn` | `mn-core` бүх Universal/Phase 13–15 синтаксыг дэмжинэ; `mn fmt --to-mn/--to-en` PASS | `selfhost/src/parser.mn` дээр Universal Stage 1–4 ба `grad()` байхгүй | **`PARTIAL`** |
| `comptime` | `mn-core/src/frontend/comptime.rs` (277 LOC) | `comptime let/fn/{...}`, хэмжээний тогтмол (`MAX_COMPTIME_STEPS=10_000`) | Зөвхөн `i64/f64/bool` утга; string/tensor/type reflection байхгүй; `selfhost`-д байхгүй | **`PARTIAL`** |
| HIR & Type Checker | `mn-core/src/engine/{hir,checker}.rs`, `selfhost/src/sema.mn` | Slot-based HIR, generics (bounded scalar), traits, structs/enums, exhaustive match | `Stmt::Spawn` нь HIR-д тусгай зангилаагүй — `End::If(true, ...)` болж буудаг (`checker.rs:676-685`) | **`PARTIAL`** |
| Tensor Shape System | `mn-core/src/shape.rs` (23 LOC), `engine/tensor.rs` (909 LOC) | Static rank-2 `f64` болон bounded rank 1..4 `TensorDyn` runtime shape шалгалт | `shape.rs`-ийн `Dimension::{Symbol, Runtime}` нь зөвхөн `phase11.rs` тестэд хэрэглэгддэг жижиг stub; бүрэн N-D dynamic broadcasting/stride байхгүй | **`PARTIAL`** |
| Contract Verifier | `crates/mn-verify/` (829 LOC) | `requires`/`ensures` `i128` интервал шинжилгээ, bounds-check арилгалт (`02_contracts` PASS) | SMT/Z3 solver байхгүй; unknown буцах утгыг `TOP_I64` болгон консерватив үздэг; `selfhost`-д байхгүй | **`WORKING` (bounded)** |
| Autodiff (AD) | `mn-core/src/engine/autodiff/` (891 LOC), `frontend/ad.rs` (63 LOC) | 1-р эрэмбийн цэвэр `grad`/`jvp`/`vjp` (scalar & static rank-2 `f64`), `@freeze`, `@no_grad` | **Зөвхөн 1 параметртэй** цэвэр функц; higher-order, control-flow/effect, multi-param, dynamic-tensor AD байхгүй (`autodiff/mod.rs:46-52`); `selfhost`-д байхгүй | **`PARTIAL`** |
| MIR / SSA / Optimizer | `mn-core/src/engine/machine/lower.rs`, `selfhost/src/{mir_ssa,opt}.mn` | MNBC lowerer + `selfhost` constant folding/CSE/DCE | Нэгдсэн universal Tensor IR (TIR) / LLVM-д чиглэсэн optimize pass manager байхгүй | **`PARTIAL`** |
| Tile Kernel IR | `mn-core/src/engine/kernel.rs` (83 LOC) | `mn kernel-ir` текст хэвлэдэг (`EXIT=0`) | **Зөвхөн текст загвар (WRITTEN-ONLY/STUB):** WGSL дотор **`tile_buf[tid] = tile_buf[tid];`** гэсэн no-op мөр хэвлэдэг, бодит код/бинар огт үүсгэдэггүй | **`WRITTEN-ONLY`** |
| AST Interpreter | `mn-core/src/engine/runtime.rs` (969 LOC) | Бүх `examples/` 100% PASS; `fib(22)` median **27.40 ms** | Single-threaded; `Stmt::Spawn` нь синхрон блок | **`WORKING`** |
| MNBC v1..18 Bytecode VM | `mn-core/src/engine/machine/{codec,execute}.rs`, `selfhost/src/mnvm.mn` | `MNBC 1..=18` decoder/verifier/disasm/exec, 100% interpreter parity; `verify_independence.sh` 5-way parity PASS | `mn` Rust VM дээр `fib(22)` **37.52 ms** (interpreter-ээс удаан!), `stage3_mn` MNVM дээр **1,255.10 ms**; `Spawn` жинхэнэ thread биш | **`WORKING`** |
| Self-Host Native (x86-64 / AArch64 / WASM32) | `selfhost/src/{codegen_x86_64,codegen_aarch64,codegen_wasm,elf_linker,runtime_native}.mn` | Linux x86-64 static zero-libc ELF64 (`fib(22)` **0.91 ms**, `fib(30)` **18 ms**), `ET_REL` `.o` (`R_X86_64_PLT32`/`64`), WASM32 (`node`-д PASS) | AArch64 нь зөвхөн `readelf` бүтэц шалгасан (энэ хост дээр ажиллахгүй); Windows PE / macOS Mach-O emitter байхгүй; Universal/AD синтаксгүй | **`PARTIAL` (Linux x86-64 & WASM32 `WORKING`)** |
| Rust MLIR 19.1.7 Emitter | `crates/mn-cli/src/mlir.rs`, `mn-core/src/engine/machine/mlir/` | `--features mlir` цэвэр эмхэтгэгдэж 360 тест давсан | `mlir-opt` / LLVM 19.1.7 суугдаагүй тул `emit-mlir` **`EXIT=2`** (`mlir-opt 19.1.7 required`) | **`BLOCKED` (toolchain)** |
| Rust Native AOT (`--target cpu`) | `crates/mn-cli/src/native/` (`bridge.c`, `native_abi_v1.h`) | C kernel ASan/UBSan (`phase18_kernel_check.py`) O0..O3 **3,322/3,322 PASS** | `mlir-opt-19` байхгүй тул `mn build --target cpu` **`EXIT=2`** (`04_cli_probe.log`) | **`BLOCKED` (toolchain)** |
| JIT Engine | — | Байхгүй (C14 шийдвэрээр хойшлуулсан) | Cranelift / LLVM ORC / tier-1 JIT огт хэрэгжээгүй | **`MISSING`** |
| C / Wasm / WIT / Python / Rust FFI | `crates/mn-ffi/` | 7 файл үүсгэдэг, `gcc`/`node`/`python3`/`rustc` 4/4 тест PASS | `mn` VM дотор жинхэнэ runtime dynamic C call байхгүй; Python гүүр subprocess | **`PARTIAL`** |
| CPU SIMD | `mn-core/src/simd.rs` (1,571 LOC), `rust_core/src/` (1,701 LOC) | AVX2/FMA/VNNI runtime dispatch, BF16/FP16/INT8/INT4, `omni_rust_core` ternary AVX2 (`9/9` unit test PASS) | Энэ хост дээр `avx_vnni` байхгүй; `rust_core` нь `mn-core`/`mn-train`-тэй холбогдоогүй | **`WORKING` (тусгаарлагдсан)** |
| CUDA | `mn-core/src/engine/machine/cuda.rs`, `resident.rs`, `tools/cuda/` | Precompiled `mn-cuda-worker` ELF64 + `mn19.ptx` (`sm_89`) git-д бий; алдааг ил тод буцаана (**silent fallback байхгүй!**) | GPU/driver/nvcc байхгүй: `mn-cuda-worker`-гүй → `EXIT=2`, байгаа үед → `Error[E_CUDA]: CUDA driver unavailable` (`EXIT=1`, `07_gpu_simd_ai.log`) | **`BLOCKED` (GPU hardware)** |
| Vulkan (Direct) | `VULKAN_BACKEND_SPEC.md` (зөвхөн баримт) | Байхгүй | Зөвхөн `tools/webgpu/mn-webgpu-worker` Python `wgpu` дотор `"Vulkan"` нэр дурдагддаг; шууд Vulkan/SPIR-V backend огт байхгүй | **`MISSING`** |
| WebGPU | `tools/webgpu/mn-webgpu-worker` (96 мөр Python) | Алдааг ил тод буцаана | **Зөвхөн `transpose` (op 7) дэмждэг Python скрипт**: `matmul.mn` → `Error[E_WEBGPU]: portable worker supports tensor transpose only`; `transpose.mn` → `ModuleNotFoundError: No module named 'wgpu'` (`08_benchmarks.log`) | **`BLOCKED` / `STUB`** |
| OpenVINO | `crates/mn-backend-openvino/`, `tools/openvino/` | SDK-гүй build хоосон library | `--features sdk` → `OPENVINO_ROOT` байхгүй (`EXIT=101`); `distributed_worker.py` нь нэг хостын `127.0.0.1` mTLS Python скрипт (`numpy` + `openvino` шаардана) | **`BLOCKED` (SDK)** |

---

## 5. Хүснэгт 4: Тестийн Багцууд ба Чанарын Бодит Шалгалт

| Тестийн багц | Ажиллуулсан команд | `Pass / Fail / Ignored` | Бодит үнэлгээ |
|---|---|---:|---|
| Rust Default Workspace | `cargo test --workspace --no-fail-fast --locked` | **`468 / 0 / 35`** | `EXIT=0`. `mn-core` (333), `mn-train` (99), `mn-cli` (22), `mn-ffi` (4), `mn-lsp` (4), `mn-verify` (3), `mn-cache` (3), `mn-backend-openvino` (0). |
| Rust MLIR Feature | `cargo test -p mn-core -p mn-cli --features mlir --no-fail-fast --locked` | **`360 / 0 / 31`** | `EXIT=0` (MLIR text-generation ба native helper тестүүд). |
| `rust_core` (`omni_rust_core`) | `cargo test --manifest-path rust_core/Cargo.toml --no-fail-fast --locked` | **`9 / 0 / 0`** | `EXIT=0` (AVX2 parity, `.oslot` roundtrip/malformed header, ternary matmul). |
| Self-Host Independence | `bash selfhost/verify_independence.sh` | **БҮГД `PASS`** | `EXIT=0` (3-way fixed point, `env -i`, 5-way parity, Node WASM32, `mn.toml` cache invalidation, 17 negative check). |
| LSP Protocol (`phase22`) | `python3 scripts/phase22_protocol.py target/release/mn-lsp` | **`PASS`** | `EXIT=0` (UTF-8 ба UTF-16 encoding). |
| Inline Doc Examples | `python3 scripts/release/verify_docs.py target/release/mn` | **`5 / 5 PASS`** | `EXIT=0` (`README.md`, `LANGUAGE_SPECIFICATION.md`, `AD_API_REFERENCE.md`, `llms.txt`). |
| Python Package Driver | `python3 scripts/test_mn_package.py` | **`10 / 0 / 1 skipped`** | `EXIT=0` (`scripts/mn_package.py` офлайн багц тест). |
| Phase 18 C Kernel Sanitizer | `python3 scripts/phase18_kernel_check.py` | **`8/8 (3,322 cases)`** | `EXIT=0` (`O0..O3`, ASan+UBSan цэвэр). |
| Workflow Security | `python3 scripts/security/check_workflows.py` | **`PASS` (5 workflows)** | `EXIT=0`. |
| SBOM Check | `python3 scripts/release/check_sbom.py` | **`FAIL (EXIT=1)`** | **Бодит зөрүү илрэв:** `SPDX namespace does not match Cargo.lock SHA-256`; `mn-cache`, `mn-ffi`, `mn-verify` `0.4.0-dev.3` пакетууд SBOM-д ороогүй (`04_cli_probe_extra.log`)! |
| Python `tests/` (`omni_peb` / `mn_dsl`) | `python3 -m unittest discover -s tests -v` | **`0 / 7 import ERROR`** | `EXIT=1`. Бүх 7 модуль `ModuleNotFoundError: pytest / numpy / torch` алдаагаар ажиллаагүй (`07_gpu_simd_ai.log`). |

### Бүх `37` `#[ignore]` Тестийн Бодит Ангилал (`01_static_scan.log`)
- **32** тест: CUDA / MNG3 worker шаардлагатай (`mn-core/tests/n09.rs`: 5, `n09_resident.rs`: 16, `n09_vm_resident.rs`: 6, `mn-train/src/nano.rs`: 5).
- **3** тест: Release timing probe (`frontend/project.rs:685`, `frontend/bench_tests.rs:7`, `engine/checker.rs:1511`).
- **1** тест: Live OpenVINO SDK (`mn-backend-openvino/src/runtime.rs:751`).
- **1** тест: Pinned MLIR 19.1.7 toolchain (`mn-core/src/engine/machine/tests.rs:392`).

> **Чанарын ажиглалт:** `mn-core` ба `mn-train`-д дифференциал/сөрөг тестүүд маш сайн хөгжсөн (хоосон тест байхгүй, `todo!()`/`unimplemented!()` байхгүй). Гэвч `mn-train/src/adapter.rs`, `bitlm.rs`, `distill.rs`, `posttrain.rs` зэрэг модулиудын тестүүд нь жижиг хязгаарлагдмал демо (жишээ нь 11 параметр эсвэл 1 бинар дараалал) дээр л ажилладаг.

---

## 6. Хүснэгт 5: Benchmark-уудын Бодит Аудит (`docs/audit/logs/08_benchmarks.log`)

| Бенчмарк / Хэмжилт | Хост дээрх бодит үр дүн (`4× Xeon 2.00GHz`) | Төлөв |
|---|---|---|
| `mn --version` (startup) | Median **`3.00 ms`** (min `2.78`, max `3.02`) | **БОДИТ ХЭМЖИЛТ (`WORKING`)** |
| `mn check examples/matmul.mn` | Median **`2.92 ms`** (min `2.88`, max `2.99`) | **БОДИТ ХЭМЖИЛТ (`WORKING`)** |
| `mn run examples/matmul.mn` (interp / vm) | Interp **`3.01 ms`** / VM **`2.92 ms`** (`[[19.0, 22.0], [43.0, 50.0]]`) | **БОДИТ ХЭМЖИЛТ (`WORKING`)** |
| `fib(22)` (`out='17711'`, 5 давталт, 1 warmup) | `stage3_native`: **`0.91 ms`**<br>`mn` (Rust interp): **`27.40 ms`**<br>`mn` (Rust VM): **`37.52 ms`** *(interp-ээс 1.37× удаан!)*<br>`stage3_mn` (selfhost MNVM): **`1,255.10 ms`** *(native-аас 1,379× удаан!)* | **БОДИТ ХЭМЖИЛТ (`WORKING`)** |
| `stage3_mn --version` | Median **`2.83 ms`** | **БОДИТ ХЭМЖИЛТ (`WORKING`)** |
| `selfhost/verify_independence.sh` дотоод benchmark | `native_fib30=0.0180s`, `native_sum1m=0.0080s`, `native_mm4x4_1k=0.0032s` | **БОДИТ ХЭМЖИЛТ (`WORKING`)** |
| `benchmarks/omni_syncslot_bench.py` | `ModuleNotFoundError: No module named 'numpy'` (`EXIT=1`) | **ГАЦСАН (`BLOCKED` — `numpy`)** |
| `benchmarks/omni_training_bench.py` | `ModuleNotFoundError: No module named 'numpy'` / `torch` (`EXIT=1`) | **ГАЦСАН (`BLOCKED` — `numpy`/`torch`)** |
| `scripts/phase16_benchmark.py`, `phase17_native.py`, `benchmarks/phase18_kernel.py` | `mlir-opt` / LLVM 19.1.7 суугдаагүй | **ГАЦСАН (`BLOCKED` — LLVM 19)** |

---

## 7. Техникийн Гол Эрсдэлүүд, Архитектурын Өр ба Бичиг Баримтын Зөрүү

1. **Хоёр компиляторын хагарал (`mn-core` vs `selfhost/src/`):** Rust `mn-core` нь Universal Stage 1–4 (`comptime`, `match_bits`, `requires`/`ensures`, `import "py:..."`, `Channel[i64]`, `@tile`, `grad()`) бүгдийг ажиллуулдаг бол `stage3_mn` (`selfhost/src/`) нь энэ **6 жишээний бүгдийг `Error[E_PARSE]` гэж унагаж байна** (`06_selfhost_bootstrap.log`).
2. **CLI ба хэрэгслийн хуваагдал:** `mn` CLI дотор `lint`, `doc`, `pkg`, `lsp`, `debug`, `bench`, `ai train` бүгд байхгүй (`EXIT=2`). Тэдгээрийн оронд тусдаа бинар (`mn-train`, `mn-lsp`, `mn-debug`), тусдаа Python скрипт (`scripts/mn_package.py`), эсвэл `stage3_mn` доторх `tools.mn` (`fmt`/`doc`/`package`) гэж **4 газар тархсан**.
3. **Хуурамч/чимээгүй бус ч төөрөгдүүлж болзошгүй нэршил:**
   - `Stmt::Spawn` нь үнэндээ `checker.rs:676-685` дээр **`if true { ... }`** болж синхрон дан урсгалаар ажилладаг (зөвхөн `Channel[i64]` нь `Arc<Mutex<...>>`).
   - `mn kernel-ir` (`engine/kernel.rs`) нь **`tile_buf[tid] = tile_buf[tid];`** гэсэн no-op текст загвар л гаргадаг.
   - `data/*.mn` нь `.mn` эх код биш, **17 MiB** хэмжээтэй **20 ширхэг `MNMF\x01` бинар checkpoint**; тэдгээрээс шалгасан `data/rel_smoke.mn` нь `MNMF: checksum mismatch` алдаа өгч байна!
   - `std/tensor.mn` (4 мөр), `std/hardware.mn` (5 мөр коммент), `std/ai/transformer.mn` (3 токен / өргөн 8), `std/ai/adapter.mn` (`4x4`) нь production-scale API биш.
4. **SBOM ба Release-ийн зөрүү:** `scripts/release/check_sbom.py` нь **`EXIT=1` унасан** (`mn-cache`, `mn-ffi`, `mn-verify` нь `release/SBOM.spdx.json`-д ороогүй, `Cargo.lock` SHA-256 таарахгүй).
5. **`mn repl`-ийн алдаа:** Олон мөрт `fn` тодорхойлолт хадгалахгүйгээр `E_MAIN` өгч, дараагийн дуудалт `E_NAME` болдог (`04_cli_probe.log`).
6. **Хэт замбараагүй root баримт бичиг ба хуучирсан тайлан:** Root хавтсанд **291** `.md` файл (`V1_RELEASE_READINESS.md`, `V1_CONFORMANCE_REPORT.md`, `PHASE_8..25_*.md`, `C01..C20_*.md`, `S01..S02_*.md`, `N25_*.md`) овоорсон ч `Cargo.toml` нь `0.4.0-dev.3` хэвээрээ; `EXPANSION_V3_MATRIX.md` нь `v0.1.0` Phase 8 үед царцсан хэвээрээ; `README.md` нь шинэ `mn-verify`/`mn-ffi`/`mn-cache`/`selfhost` болон `mn-lsp`-ийг дурдаагүй. Мөн root-д `fact.mn`, `hello/`, `entry_test/`, `data/*.mn` (17 MiB) зэрэг scratch файлууд коммитлогдсон.
7. **Git-д бинар коммитлогдсон:** `tools/cuda/mn-cuda-worker` (118 KB ELF64 бинар) ба `tools/cuda/mn19.ptx` (148 KB PTX) нь source repo-д хадгалагдсан бөгөөд `tools/cuda/README.md` нь *"The repository does not vendor CUDA or PTX"* гэж бичсэнтэйгээ **зөрчилдөж байна**!
8. **Rust VM гүйцэтгэлийн гажуудал:** `fib(22)` дээр Rust `mn` VM (`37.52 ms`) нь AST interpreter-ээс (`27.40 ms`) **1.37× удаан**, харин `stage3_mn` MNVM нь `1,255.10 ms` (native-аас **1,379× удаан**) байна.
