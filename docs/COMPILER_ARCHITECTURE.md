# Mongolia v1.0.0 Compiler Architecture

## 1. Dual-Track Architecture
1. **Stage-0 Bootstrap (`crates/`):** Rust workspace compiler seed isolated under `bootstrap/rust/`, producing `mn`, `mn-train`, `mn-lsp`, and `mn-dap`.
2. **Self-Hosted Compiler (`selfhost/src/`):** Pure `.mn` compiler compiling itself into a static zero-libc ELF64 x86-64 binary (`Stage-2 == Stage-3` bit-for-bit identical under clean-room `env -i`).

## 2. Multi-Level IR Pipeline (`crates/mn-ir`)

```
.mn source (EN / MN UTF-8 NFC)
   -> Canonical Lexer & Parser (AST)
   -> Type / Shape / Move / Contract Checker
   -> HIR (canonical bilingual-normalized, round-trippable)
   -> SSA IR (CFG, Phi, Cooper-Harvey-Kennedy dominators) + Tensor IR (shapes, layout, device, AD)
   -> Verifier (type soundness, dominance, shape & device checks)
   -> Backends:
        |-- AST Interpreter (`mn run --backend interpreter`)
        |-- MNBC 1..=18 Bytecode VM (`mn run --backend vm`)
        |-- W^X x86-64 JIT (`mn run --jit`, SHA-256 disk cache)
        |-- LLVM IR -> Clang AOT (`mn build --release [--static-lib|--shared-lib] [-g]`)
        |-- Multi-Dialect MLIR (`func`/`arith`/`scf`/`tensor`/`linalg`/`gpu`)
        `-- WASM32 & C99 FFI (`mn bindgen`)
```

Inspect any IR stage directly:

```bash
mn build app.mn --emit=hir
mn build app.mn --emit=ssa
mn build app.mn --emit=tir
mn build app.mn --emit=llvm
mn build app.mn --emit=mlir
```

## 3. CPU SIMD & Platform Abstraction Layer (`mn_core::simd`, `mn_ir::pal`)
- Runtime feature dispatch selects `AVX2+FMA` on x86-64, `NEON` on AArch64, or scalar fallback.
- `mn_ir::pal` provides cross-target ABI layouts (`x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`, `x86_64-apple-darwin`, `aarch64-apple-darwin`), W^X `mmap`/`mprotect`, `dlopen`/`dlsym`, and monotonic timers.

## 4. Verification Example

```mn
fn main() {
    let x: i64 = 10;
    let y: i64 = 32;
    print(x + y);
}
```
