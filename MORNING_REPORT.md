# Өглөөний тайлан — Mongolia (`.mn`) Universal Language (`feat/universal-mn-overnight`)

**Салбар (branch):** `feat/universal-mn-overnight`  
**Суурь хувилбар:** `0.4.0-dev.3` (`Cargo.toml`)  
**Статус:** Бүх 6 үе шат (Шат 0–5) хэрэгжиж, бүх тест болон `clippy` шалгалтыг **0 алдаа, 0 анхааруулгатай** давсан.  
*(Өмнөх OMNI-PEB даалгавар ба түүний тайлан `feat/omni-peb` салбар дээрх `1332eb6` коммитод бүрэн хадгалагдаж байгаа.)*

---

## 1. Хийгдсэн ажлууд (Шат 0–5)

| Шат | Коммит | Гол хэрэгжилт |
|-----|--------|---------------|
| **Шат 0** | `d1996cf` | Репогийн аудит, `feat/universal-mn-overnight` салбар, `docs/ARCHITECTURE_RFC.md`, `docs/DECISIONS.md`, `PROGRESS.md`, `SKILL.md`, `AGENTS.md` нэмэлт |
| **Шат 1** | `d35251c` | Хос хэлний алдагдалгүй форматлагч (`mn fmt --to-mn` / `--to-en`), SOV `|>` pipe оператор, `0x`/`0b` бүхэл тоон литерал, `BitSlice` (`match_bits` / `бит_тааруулах`), `Option`/`Result` exhaustive match (`E_EXHAUSTIVE`), `--error-format=json` (`diagnostics::render_json`), `MNBC 18` өргөтгөл (`MNBC 1..=17` бүрэн нийцтэй) |
| **Шат 2** | `0c130bd` | `comptime` / `компиляцийн` үнэлэгч (`comptime let`, `comptime fn`, `comptime { ... }`, массив/тензорын хэмжээний тогтмол илэрхийлэл), `Allocator`/`Хуваарилагч` + `@stack/@arena/@heap/@gpu/@ram` (`std::mem`), `requires`/`ensures` (`шаардана`/`батална`) гэрээ, шинэ zero-dep crate **`crates/mn-verify`** (`mn verify-contracts`) ба статик батлагдсан bounds-check арилгалт |
| **Шат 3** | `33d7307` | `extern "C"` / `гадаад "C"`, `import "py:..."` / `"rust:..."` / `"c:..."`, шинэ zero-dep crate **`crates/mn-ffi`** (`.h`, `_abi.c`, `.wit`, `.mjs`, pure-Rust binary `.wasm`, Python `ctypes` `.py` + аюулгүй `python3` subprocess гүүр, Rust `_bindings.rs`), `mn bindgen` |
| **Шат 4** | `3433c2d` | Шинэ zero-dep crate **`crates/mn-cache`** (pure-Rust FIPS 180-4 SHA-256 + атомик `.mn-cache/objects/<sha256>` диск кэш + эвдрэл/өөрчлөлт илрүүлэлт), `f8_e4m3`/`i4`/`trit`, `SIMD[f64, N]` (`std::simd`), блок-түвшний `kernel`/`цөм` + `@tile(M, N)` (`mn kernel-ir`), `@grad`/`@no_grad`/`@checkpoint`/`@freeze` ба `@freeze(expr)` stop-grad, `Channel[i64]`/`spawn` (`std::sync`), BAML-хэв маягийн `std/ai/structured.mn` (`std::json`, `std::ai`) |
| **Шат 5** | *(энэ коммит)* | Span-гүй `canonical_dump()` / `canonical_hir()` (EN ба MN ижил SHA-256 кэш hit баталсан), `examples/universal/` 5 хос (10 файл) жишээ, `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt` (шинэ crate-ууд), шинэчилсэн `SKILL.md` ба `MORNING_REPORT.md` |

Шинэ 3 workspace crate (`mn-verify`, `mn-ffi`, `mn-cache`) бүгд `#![forbid(unsafe_code)]`, **0 гаднын dependency** (зөвхөн `mn-core` ба Rust `std`).

---

## 2. Тест ба чанарын шалгалтын бодит үр дүн

### `cargo test --workspace` — **456 passed, 0 failed, 35 ignored**
| Crate | Passed | Failed | Ignored | Тайлбар |
|-------|--------|--------|---------|---------|
| `mn-core` | 321 | 0 | 30 | `lib` (86, `depth_limit` + `ordinary_jvp` OK), бүх регресс + `universal_stage1` (5/5), `universal_stage2` (4/4), `universal_stage4` (5/5), doc-test (1/1); 30 ignored нь CUDA/release timing probe |
| `mn-train` | 99 | 0 | 5 | Бүгд ногоон; 5 ignored нь CUDA тест |
| `mn-cli` | 22 | 0 | 0 | `unit` (1), `cli` (15), `phase12` (1), `phase13` (2), `universal_cli` (3) |
| `mn-ffi` | 4 | 0 | 0 | Бодит `gcc -std=c99 -Wall -Werror`, `node` + `.wasm`/`.mjs`, `gcc -shared -fPIC` + `python3` `ctypes` + `invoke_python("math","sqrt",[144.0]) == 12.0`, `rustc --crate-type lib`, EN==MN артефакт |
| `mn-lsp` | 4 | 0 | 0 | Шинэ бүх `Type` хувилбарыг дэмждэг |
| `mn-verify` | 3 | 0 | 0 | Эерэг/сөрөг `requires`/`ensures`, тэгд хуваах, `i64` overflow, bounds-check арилгалт |
| `mn-cache` | 3 | 0 | 0 | NIST SHA-256 вектор, EN==MN ижил хэш (nested `if`/`while`/`match` орсон), tamper илрүүлэлт |
| `mn-backend-openvino` | 0 | 0 | 0 | Хэвээр нийцтэй |

### Нэмэлт шалгалтууд
- **`cargo clippy --workspace --all-targets -- -D warnings`:** амжилттай (0 алдаа, 0 анхааруулга).
- **`cargo fmt` (`mn-verify`, `mn-ffi`, `mn-cache`):** форматлагдсан.
- **5 хос жишээний parity (`interpreter` == `vm` == EN == MN):**
  - `01_cli_bitslice`: `37`, `60` — OK
  - `02_contracts`: `4`, `6` — OK (`mn verify-contracts`: `OK: functions=3 contracts=6 eliminated_bounds_checks=1` хоёулаа)
  - `03_polyglot_ffi`: `42`, `720`, `7.0` — OK (`mn bindgen --all`: `.h`, `_abi.c`, `.wit`, `.mjs`, `.wasm`, `.py`, `_bindings.rs` 7 файл үүсгэв)
  - `04_concurrency`: `42` — OK
  - `05_ai_compute`: `3.5`, `3`, `-1`, `20.0`, `6.0`, `3.0`, `true`, `verify` — OK (`mn kernel-ir`: CPU SIMD `tile=(16, 16) lanes=4 avx2=true fma=true` + WGSL IR гаргав)
- **EN/MN ижил SHA-256 кэш hit шалгалт:**
  - `mn build examples/universal/01_cli_bitslice_en.mn --cache` → `cache miss 9b355ba3af6d80bb81ca7a8f3ae01a33597676584e3f98f030d291888a1cb7f2`
  - `mn build examples/universal/01_cli_bitslice_mn.mn --cache` → `cache hit 9b355ba3af6d80bb81ca7a8f3ae01a33597676584e3f98f030d291888a1cb7f2` (`entries=1 bytes=3014`)

---

## 3. Шинэ CLI командууд ба жишээнүүд

### Шинэ CLI командууд (`mn`)
- `mn fmt FILE [--to-mn|--to-en] [--check] [--stdout]`
- `mn check FILE [--error-format=json] [--lang en|mn]`
- `mn verify-contracts FILE [--error-format=json] [--lang en|mn]`
- `mn bindgen FILE [--c|--wit|--wasm|--python|--rust|--all] [-o OUT_DIR]`
- `mn build FILE --cache`
- `mn cache hash FILE | status [DIR] | clear [DIR]`
- `mn kernel-ir FILE`

### Жишээ файлууд (`examples/universal/`)
1. `01_cli_bitslice_en.mn` / `01_cli_bitslice_mn.mn` — `|>` pipe, `0x` hex, `match_bits`, `Result`
2. `02_contracts_en.mn` / `02_contracts_mn.mn` — `comptime`, `@stack`, `std::mem`, `requires`/`ensures`, bounds-check арилгалт
3. `03_polyglot_ffi_en.mn` / `03_polyglot_ffi_mn.mn` — `import "py:math"`, `extern "C"` экспорт
4. `04_concurrency_en.mn` / `04_concurrency_mn.mn` — `Channel[i64]` + `spawn`
5. `05_ai_compute_en.mn` / `05_ai_compute_mn.mn` — `f8_e4m3`/`i4`/`trit`, `SIMD`, `@tile kernel`, `@grad`/`@freeze`, `std::ai::structured`

---

## 4. Fallback ба орчны хүрээний ил тод тэмдэглэл
- **Гэрээний баталгаажуулагч (`mn-verify`):** Гаднын Z3/SMT сан суулгахгүйгээр цэвэр Rust `i128` интервал абстракт интерпретатор (`domain.rs`) ашигласан. `match collections::get(...)` зэрэг үл мэдэгдэх интервалын буцах утгыг консерватив `TOP_I64` гэж үздэг тул худал-аюулгүй (unsound) баталгаа гаргахгүй.
- **Зэрэгцээ гүйцэтгэл (`spawn` / `Channel[i64]`):** `Channel[i64]` нь бодит thread-safe `Arc<(Mutex<VecDeque<i64>>, Condvar, AtomicBool)>` дээр суурилна; `spawn` / `ажил` блок нь орфан OS thread үлдээхгүй, AST interpreter ба MNBC bytecode VM хоёр дээр 100% детерминистик ижил үр дүн өгөх бүтэцлэгдсэн (structured isolated) блок байдлаар буудаг (`return`/`break`/`continue` гадагш зугтвал `E_CONTROL`).
- **GPU / LLVM / Wasmtime:** Энэ машин GPU-гүй (`4× Intel Xeon`, AVX2/FMA, LLVM болон `wasmtime` суугдаагүй) тул:
  - `kernel` / `@tile` нь CPU SIMD болон зөөврийн WGSL compute IR (`mn kernel-ir`) гаргана.
  - `.wasm` артефактыг цэвэр Rust-аар бинар `\0asm\x01\0\0\0` болгон үүсгэж `node` дээр бодитоор ажиллуулж баталгаажуулсан.
  - Python interop нь `ctypes` wrapper үүсгэж, мөн allowlist хамгаалалттай `python3` subprocess гүүрээр (`invoke_python`) ажиллана.
- **Өмнөх OMNI-PEB ажил:** `feat/omni-peb` салбар дээр бүрэн хэвээрээ хадгалагдсан.

---

## 5. Өглөө сэрээд шууд турших 5 команд

```bash
# 1. Хос хэлний формат хөрвүүлэлт ба BitSlice/pipe жишээ ажиллуулах
cargo run -p mn-cli -- fmt examples/universal/01_cli_bitslice_en.mn --to-mn --stdout
cargo run -p mn-cli -- run examples/universal/01_cli_bitslice_mn.mn --backend vm

# 2. Гэрээний статик баталгаажуулалт ба bounds-check арилгалтыг шалгах
cargo run -p mn-cli -- verify-contracts examples/universal/02_contracts_mn.mn

# 3. Нэг .mn файлаас C / Wasm / WIT / Python / Rust бүх binding үүсгэх
cargo run -p mn-cli -- bindgen examples/universal/03_polyglot_ffi_en.mn --all -o /tmp/mn_demo && ls -la /tmp/mn_demo

# 4. EN болон MN хувилбарууд ижил SHA-256 кэш ашиглаж байгааг харах
cargo run -p mn-cli -- cache hash examples/universal/01_cli_bitslice_en.mn
cargo run -p mn-cli -- cache hash examples/universal/01_cli_bitslice_mn.mn

# 5. Tile kernel IR (CPU SIMD + WGSL) болон AI compute жишээ ажиллуулах
cargo run -p mn-cli -- kernel-ir examples/universal/05_ai_compute_en.mn
cargo run -p mn-cli -- run examples/universal/05_ai_compute_mn.mn --backend vm
```
