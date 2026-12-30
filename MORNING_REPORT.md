# ӨГЛӨӨНИЙ ТАЙЛАН (`mongolia-lang` · `feat/mn-audit-fixes-v1`)

**Хугацаа / Суурь:** `0.4.0-dev.3` (`c9f3419` / `docs/audit/` үндсэн цэгээс `feat/mn-audit-fixes-v1` салбар дээр Phases 0–7 бүрэн хэрэгжиж, бүх шалгалт `EXIT=0` давсан)  
**Хост орчин:** Linux x86-64 GNU, 4-core Xeon (`CARGO_BUILD_JOBS=3`), `rustc 1.100.0`, Python `3.12.16`, Node `v22.23.5`, `gcc 13.3.0` (физик GPU, `mlir-opt-19`, `OPENVINO_ROOT`, `numpy`/`torch`/`wgpu` байхгүй).

---

## 1. Өмнө vs Дараа харьцуулсан хүснэгт (Before vs After)

| Үзүүлэлт / Шалгалт | Өмнө (`0.4.0-dev.3` / `c9f3419`) | Дараа (`feat/mn-audit-fixes-v1`) | Төлөв / Дүгнэлт |
|---|---|---|---|
| `cargo test --workspace --no-fail-fast --locked` | `468 passed, 0 failed` | **`501 passed, 0 failed, 35 ignored`** | `+33` шинэ тест, 100% ногоон |
| `cargo test -p mn-core -p mn-cli --features mlir --no-fail-fast --locked` | `360 passed, 0 failed` | **`381 passed, 0 failed, 31 ignored`** | `+21` шинэ тест (`llvm_ir.rs`, `jit.rs`, etc.) |
| `cargo test --manifest-path rust_core/Cargo.toml --no-fail-fast --locked` | `9 passed, 0 failed` | **`9 passed, 0 failed`** | BitNet / AVX2 / SyncSlot хэвээр ногоон |
| `python3 scripts/release/check_sbom.py` | **`FAIL` (`EXIT=1`)** (`mn-cache`/`mn-ffi`/`mn-verify` дутуу) | **`PASS` (`EXIT=0`)** (`28` package, SHA-256 бүрэн таарсан) | `scripts/release/update_sbom.py` ба `mn sbom` нэмэгдсэн |
| `env -i target/selfhost/stage3_mn check` (10 Universal + `energy{,_mn}.mn`) | **`FAIL` (`Error[E_PARSE]`)** | **`PASS` (`12/12`, `EXIT=0`)** | `\|>`, `0x`/`0b`, `match_bits`, `comptime`, `requires`/`ensures`, MN/EN parity |
| 3-way bit-for-bit fixed point (`stage1 == stage2 == stage3`) | `bda497b6...` (`1,344,488` байт) | **`69853a3aa08e40f4d796e0d454b9acfa7258f47e5a5f376651114e777f4eab55`** (`1,424,568` байт) | **`PASS`** (`selfhost/verify_independence.sh` `EXIT=0`) |
| `Stmt::Spawn` (`crates/mn-core/src/engine/checker.rs`) | Хуурамч **`if true { ... }`** синхрон | Жинхэнэ OS-thread **`End::Spawn` / `Op::Spawn`** (`MNBC 19`, blocking `Mutex`+`Condvar` суваг) | Ping-pong rendezvous & fan-in тест `PASS` (`MNBC 1..=18` хадгалсан) |
| `mn kernel-ir` (`crates/mn-core/src/engine/kernel.rs`) | No-op **`tile_buf[tid] = tile_buf[tid];`** | Жинхэнэ **`@workgroup_size(16, 16, 1)` WGSL** + CPU SIMD lowering | WGSL бүтэц ба CPU parity тест `PASS` |
| `fib(22)` (`out=17711`) — Rust AST Interpreter | `27.40 ms` | **`13.084 ms` median** (`12.989 ms` min) | `mn bench` (1 warmup + 5 run, sha256 `29fcac9390a09729`) |
| `fib(22)` (`out=17711`) — Rust Bytecode VM | `37.52 ms` (interp-ээс удаан!) | **`10.174 ms` median** (`10.105 ms` min) | **`3.69x` хурдассан**, interpreter-ийг давсан (`< 15 ms`!) |
| `fib(22)` (`out=17711`) — Rust Register-IR JIT (`--jit`) | Байхгүй (`MISSING`) | **`2.059 ms` median** (`1.993 ms` min) | Хуучин VM-ээс **`18.2x` хурдан**, safe Rust! |
| `fib(22)` (`out=17711`) — `stage3_native` / `stage3_mn` MNVM | `0.91 ms` native | **`0.569 ms` median** native (`0.488 ms` min) / `2296.612 ms` MNVM | `stage3_mn build` static ELF64 |
| `mn ai bench` (`avx2=true fma=true`, `64x64`) | Байхгүй | GEMM scalar `0.0349 ms` → SIMD **`0.0303 ms` (`1.15x`)**, BitNet 1.58b **`0.0241 ms` (`12.80x` vs FP32)** | Бодит CPU хэмжилт |
| `mn repl` олон мөр `fn`/`функц`, `struct`, `let` | **`FAIL`** (`E_MAIN` алдаа) | **`PASS`** (`ReplSession` persistent `defs`/`lets`, EN+MN тест ногоон) | `cli.rs::repl_persists_multiline_defs_and_lets_bilingual` |
| `data/*.mn` ба `data/rel_smoke.mn` (`MNMF` checksum) | `17` CRLF-гэмтэлтэй `data/*.mn`, checksum mismatch | **`PASS`** (`data/rel_smoke.{mnmf,mn}`, `resume3_2.mnmf`, `tiny_steps.mnmf` бүгд valid CRC + `E_BINARY_MODEL` хамгаалалт) | `.gitattributes` `-text` хамгаалалт |
| Өмнө нь `EXIT=2` байсан 7 CLI команд (`lint`, `doc`, `pkg`, `lsp`, `debug`, `bench`, `ai`) + `sbom` | **`EXIT=2`** (хэрэгжээгүй) | **Бүгд `EXIT=0`** (`crates/mn-cli` дотор бүрэн холбогдсон + интеграц тест `PASS`) | Multi-file `mn-lsp`, JSON-RPC 2.0 `mn debug --dap`, RFC 8032 Ed25519 |
| Давтагдах бүтээлт (`SOURCE_DATE_EPOCH=1766707200`) | Шалгагдаагүй | **`78ae56c42fa1213b3ac59130e3cbc33adc318e02b227cfd0d2f725f3c20a92d2`** (`repro-a == repro-b`) | Бит-бүрээр яг ижил `mn` release binary |
| `examples/` (`34` файл) | `34/34` | **`34/34 PASS`** (`28` шууд + `4` `phase13` run/test + `2` expected-negative `shape_mismatch`) | `phase13/{english,mongolian}` `mn run`/`mn test` PASS |
| `scripts/release/verify_docs.py` | `5/5 PASS` | **`5/5 PASS`** | 4 үндсэн `.md` блок хөндөгдөөгүй |
| `scripts/phase22_protocol.py` (`mn-lsp`) | `PASS` | **`PASS`** (UTF-16 & UTF-8) | Multi-file + tensor shape hover + EN/MN completion нэмэгдсэн |
| `scripts/test_mn_package.py` | `10 ok, 1 skipped` | **`11/11 OK`** (`test_vm` ороод) | `MN_TEST_COMPILER=$PWD/target/release/mn` |
| `scripts/phase18_kernel_check.py` | `PASS` | **`PASS`** (O0–O3 runtime dispatch & ASan/UBSan, `3,322` case) | Бүх тохиолдол ногоон |
| `scripts/security/check_workflows.py` | `PASS` | **`PASS`** (5 workflow, 0 алдаа) | Цэвэр |
| `python3 -m unittest discover -s tests -v` | `0/7 import ERROR` | **`12 tests OK (skipped=7, 0 errors, 0 failures)`** | `torch`/`numpy` optional guard |
| Албан ёсны 50 чиглэлийн оноо (`IMPLEMENTED / PARTIAL / BLOCKED / MISSING`) | `0 / 26 / 4 / 20` | **`1 / 27 / 3 / 19`** | `#41` `IMPLEMENTED`, `#16` `BLOCKED`→`PARTIAL`, `#42` `MISSING`→`PARTIAL` |

---

## 2. Үе шат бүрээр (Phase 0–7) хийсэн бодит өөрчлөлт ба Git Commit-ууд

Бүх өөрчлөлт `feat/mn-audit-fixes-v1` салбар дээр хадгалагдсан (`main` салбарыг шууд өөрчлөөгүй, `docs/audit/` хэвээр):

- **Phase 0 (`a406968`) — `fix(phase0): sync SBOM, fix REPL defs, repair MNMF checksum, organize root docs`:**
  - `scripts/release/update_sbom.py` нэмж `release/SBOM.spdx.json`-г `Cargo.lock`-той тааруулсан (`check_sbom.py` `EXIT=0`).
  - `mn repl`-ийг `ReplSession` олон мөрийн `defs`/`lets` төлөвтэй болгож `E_MAIN` алдааг бүрэн зассан.
  - `.gitattributes` шинэчилж, `data/rel_smoke.{mnmf,mn}` сэргээж, CRLF-ээр эвдэрсэн `17` файлыг цэвэрлэж, `E_BINARY_MODEL` хамгаалалт нэмсэн.
  - Root хавтаснаас хуучин `256` түүхэн `.md` файлыг `docs/archive/` руу цэгцтэй зөөж, `README.md`/`tools/cuda/README.md` баримтыг үнэн зөв болгож, Python `tests/` тестүүдэд optional-dep guard тавьсан.
- **Phase 1 (`594b086`) — `feat(phase1): real End::Spawn concurrency, real kernel codegen, fast VM, N-D TIR and multi-param AD`:**
  - Хуурамч `if true` `Stmt::Spawn`-г устгаж, жинхэнэ OS-thread `End::Spawn` / `Op::Spawn` (`MNBC 19`, `MNBC 1..=18` нийцтэй) + blocking `Mutex`+`Condvar` суваг нэмсэн.
  - `kernel.rs` no-op загварыг жинхэнэ WGSL compute shader (`@workgroup_size(16, 16, 1)`) ба CPU SIMD lowering-ээр сольсон.
  - Fast VM (`execute_fast`) нэмж `fib(22)`-ийг `37.52 ms`-ээс `10.174 ms` болгон хурдасгасан.
  - N-D `ShapeIR` (`crates/mn-core/src/shape.rs`) ба олон параметртэй reverse-mode AD `Tape` (`crates/mn-core/src/engine/autodiff/tape.rs`, `eps=1e-6`, `max_abs_err < 1e-7`, `[1000, 1001, 999]` extreme-logit safe) нэмсэн.
- **Phase 2 (`48dc169`) — `feat(phase2): selfhost universal syntax parity with 3-way fixed point and cross-OS PAL`:**
  - `selfhost/src/{unicode,lexer,parser,sema,mir_ssa}.mn` шинэчлэн `stage3_mn` дээр `|>`, `0x`/`0b`, `match_bits`, `comptime`, `requires`/`ensures`, `@stack`/`@arena`/`@heap`, `spawn`, `@freeze`, хос хэлний бүх түлхүүр үг дэмжүүлж, `12/12` `stage3_mn check` давсан ба 3-way fixed point хадгалсан.
  - Safe-Rust cross-OS PAL (`crates/mn-core/src/pal.rs`) нэмж 5 OS/arch triple + `wasm32` ABI шалгалт бий болгосон.
- **Phase 3 (`534fa0f`) — `feat(phase3): CPU SIMD kernels, deterministic MLIR/LLVM lowering, AOT/JIT parity`:**
  - `crates/mn-core/src/simd.rs` дотор `KernelKind::Neon`, `NF4_TABLE`, AVX2+FMA/NEON/scalar `gemm_f32`/`gemm_f64`/`rmsnorm_f32`/`softmax_f32`/`matmul_ternary_f32`/`matmul_nf4_f32` нэмсэн.
  - `mlir/ops.rs` (`Ne`/`Le`/`Gt`/`Ge`/`Or`) ба deterministic textual LLVM IR + бүтэц шалгагч (`mlir/llvm_ir.rs`, optional `mlir-opt-19` hook) нэмсэн.
  - Safe-Rust unboxed Register-IR JIT (`machine/jit.rs`, `--jit`/`--backend jit`, `fib(22)` `2.059 ms`, Interp == VM == JIT parity) нэмсэн.
- **Phase 4 (`f891123`) — `feat(phase4): GPU capability contract, MNG3 persistent pool, full WGSL/CUDA emitters`:**
  - `docs/GPU_CAPABILITY_CONTRACT.md` ба `engine/gpu_contract.rs` (`GpuCapabilities`, `negotiate()`, `Mng3SlabPool` zero-churn allocator, OOM guard) нэмсэн.
  - 8-kernel WGSL + CUDA C++ emitters (`engine/gpu_emitters.rs`), 9-kernel `tools/webgpu/mn-webgpu-worker`, SDK-гүй үед цэвэр `OpenVinoError::SdkNotConfigured` оношилгоо өгдөг `mn-backend-openvino` хэрэгжүүлсэн.
- **Phase 5 (`152f2fd`) — `feat(phase5): unified mn ai engine — Transformer, LoRA/QLoRA, BitNet 1.58b, KV cache, distillation, DDP`:**
  - `mn-train` library API (`run_cli`) нээж `mn-cli`-д холбон (`Cargo.lock` дотоод холбоос + SBOM sync) нэгдсэн `mn ai` (`train`, `eval`, `infer`, `quantize`, `distill`, `bench`, etc.) үүсгэсэн.
  - `transformer.rs` (Pre-norm, `RMSNorm`, `RoPE`, `GQA`/`MHA`, `SwiGLU`, AdamW, central FD check, `data/tiny_test.txt` дээр алдагдал буурсан), `kv_cache.rs` (`Contiguous`/`SlidingWindow`/`Paged`, `FP32`/`BF16`/`INT8`, uncached == cached `< 1e-5`), `lora.rs` (LoRA/rsLoRA merge/unmerge parity + NF4 double-quant QLoRA `>= 3.5x` vs FP16), `bitnet_158.rs` (`>= 14x` vs FP32, STE QAT, SIMD/GPU emitter parity), `distill_v2.rs` (Forward KL + Schulman `k3 >= 0` Reverse KL), `atomic_ckpt.rs` (temp-rename CRC-32 `MNMF` bit-for-bit resume), `ddp.rs` (2 ба 4 OS-thread Ring-AllReduce, `< 1e-12`).
- **Phase 6 (`1061b36`) — `feat(phase6): unified mn CLI, mn pkg, multi-file LSP, JSON-RPC DAP, Ed25519 signing`:**
  - Pure safe-Rust FIPS 180-4 SHA-512 + RFC 8032 Ed25519 (`crates/mn-cache/src/ed25519.rs`, RFC 8032 §7.1 Test Vector 1 & 2 + 1-byte tamper test `PASS`).
  - Multi-file `mn-lsp` (`lsp.rs`: workspace index, verbatim `Tensor<f64,[M,N]>` hover, bilingual EN+MN completion) ба JSON-RPC 2.0 `dap.rs` (`mn debug --dap`, `mn-debug --dap`).
  - Бүх дутуу `mn` дэд командууд: `pkg`, `lint`, `doc`, `lsp`, `debug`, `bench`, `sbom` (`Cargo.lock` дотоод `mn-lsp` холбоос + SBOM sync) болон `editors/vscode/` өргөтгөл нэмэгдсэн.
- **Phase 7 (энэ commit) — `chore(phase7): v1.0 verification, reproducible build check, post-fix scorecard, MORNING_REPORT.md`:**
  - Давтагдах бүтээлт (`SOURCE_DATE_EPOCH=1766707200`, `repro-a == repro-b`), бүх 13 шалгалт, бодит benchmark хэмжилт, `docs/SPEC_v1.0.md`, `docs/ISSUES.md`, `docs/audit/04_POST_FIX_GAP_SCORECARD.md`, `CHANGELOG.md`, `SKILL.md`, `README.md` (prose only) болон энэхүү `MORNING_REPORT.md` шинэчлэгдсэн.

---

## 3. Энэ хостын техник хязгаарлалтаас шалтгаалан үлдсэн хэсгүүд (шударгаар)

Дэлгэрэнгүй бүртгэл `docs/ISSUES.md` файлд байна. Ямар ч хуурамч GPU үр дүн эсвэл чимээгүй skip ашиглаагүй:

1. **`HOST-CUDA-01` (`#13`, `#18` — `BLOCKED`):** Физик NVIDIA GPU, CUDA driver, `nvidia-smi`, `nvcc` байхгүй. `Mng3SlabPool`, capability contract, CUDA C++ kernel emitter болон CPU reference parity тестүүд бүрэн `PASS`, харин 32 ignored CUDA тест GPU runner (`sm_80`/`sm_89`) шаардана.
2. **`HOST-WEBGPU-01` (`#18` — `BLOCKED`):** Vulkan ICD болон Python `wgpu` суугдаагүй. `tools/webgpu/mn-webgpu-worker` нь 9-kernel WGSL registry болж өргөжсөн, бүх 8 kernel emitter CPU дээр бүтцийн шалгалт давсан; амьд GPU dispatch үлдсэн.
3. **`HOST-MLIR-01` (`#07` — `PARTIAL` / host-blocked tool):** `mlir-opt-19` / LLVM 19.1.7 суугдаагүй. `--features mlir` нь `381 passed, 0 failed` бөгөөд deterministic `.mlir` ба `.ll` emitter/verifier нь ажиллаж байна; гадаад `mlir-opt-19` ба `phase17_native.py` шалгалтыг LLVM 19-тэй хост дээр гүйцэтгэнэ.
4. **`HOST-OPENVINO-01` (`#19` — `BLOCKED`):** `OPENVINO_ROOT` SDK ба NPU/TPU байхгүй. Default workspace build алдаагүй хөрвүүлэгдэж, SDK-гүй үед `OpenVinoError::SdkNotConfigured` цэвэр оношилгоо өгнө.
5. **`HOST-PY-AI-01` (`#35`, `#47` — `PARTIAL`):** Python `numpy`/`torch` суугдаагүй тул хуучин Python тестүүдийг optional-dep skip guard-аар хамгаалсан (`12 tests OK, skipped=7`). Гол AI engine нь Rust (`mn ai`) дотор бүрэн ажилладаг.
6. **`HOST-OS-01` (`#17`, `#50` — `PARTIAL`):** Энэ хост зөвхөн Linux x86-64 GNU (`avx_vnni`-гүй). `pal.rs` нь 5 OS/arch + `wasm32` ABI-г загварчилсан боловч Windows/macOS/AArch64 дээр live CI run хийх үлдсэн.

---

## 4. Өглөө сэрээд шууд баталгаажуулах 8 бэлэн команд

```sh
git log --oneline -n 8
CARGO_BUILD_JOBS=3 cargo test --workspace --no-fail-fast --locked
CARGO_BUILD_JOBS=3 cargo test -p mn-core -p mn-cli --features mlir --no-fail-fast --locked
CARGO_BUILD_JOBS=3 cargo test --manifest-path rust_core/Cargo.toml --no-fail-fast --locked
bash selfhost/verify_independence.sh
python3 scripts/release/check_sbom.py && python3 scripts/release/verify_docs.py target/release/mn
python3 scripts/phase22_protocol.py target/release/mn-lsp && MN_TEST_COMPILER=$PWD/target/release/mn python3 -m unittest discover -s scripts -p test_mn_package.py -v
target/release/mn ai bench && target/release/mn --help
```
