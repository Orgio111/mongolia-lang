# Mongolia Language (`.mn`) Normative Specification v1.0.0

**Edition:** `2026`  
**Release:** `1.0.0`  
**Status:** Normative / Frozen

---

## 1. Lexical Structure & Dual-Script Normalization

1. **Source Encoding:** Valid UTF-8 only (`E_UTF8` on invalid byte sequences). Maximum single-file source size: `1 MiB` (`MAX_SOURCE_BYTES`).
2. **Identifier Normalization:** Identifiers are canonicalized to Unicode NFC and preserve exact byte spans for diagnostics, LSP, and DWARF line mapping.
3. **Comments:** Line comments `// ...`, doc comments `/// ...`, and block comments `/* ... */`.
4. **Canonical Bilingual Token Path:** Every Mongolian Cyrillic keyword maps 1-to-1 to the exact same canonical token kind as its English counterpart before parsing, typechecking, IR lowering, and code generation:

| English | Mongolian (Cyrillic) | Role |
|---|---|---|
| `fn` | `функц` | Function declaration |
| `let` | `хувьсагч` | Immutable binding |
| `mut` | `өөрчлөгдөх` | Mutable binding qualifier |
| `const` | `тогтмол` | Constant declaration |
| `if` | `хэрэв` | Conditional branch |
| `else` | `үгүйбол` | Alternate branch |
| `loop` | `давтах` | Unconditional loop |
| `while` | `зуур` | Conditional loop |
| `for` | `бүр` | Iterator loop |
| `in` | `дотор` | Iterator binding |
| `return` | `буцаах` | Return from function |
| `break` | `зогсох` | Exit loop |
| `continue` | `үргэлжлэх` | Next iteration |
| `struct` | `бүтэц` | Product type |
| `enum` | `тоочилт` | Sum type |
| `trait` | `шинж` | Interface/trait |
| `impl` | `хэрэгжүүлэх` | Implementation block |
| `import` | `импорт` | Module import |
| `module` | `модуль` | Module declaration |
| `as` | `гэж` | Import alias |
| `pub` | `нийтийн` | Public visibility |
| `move` | `шилжүүлэх` | Bounded explicit move |
| `true` / `false` | `үнэн` / `худал` | Boolean literals |
| `print` | `хэвлэх` | Stdout print intrinsic |
| `Tensor` | `Тензор` | Tensor type constructor |
| `grad` | `уламжлал` | Reverse-mode autodiff |
| `match` | `тохируулах` | Pattern match |
| `extern` | `гадаад` | Foreign ABI declaration/export |
| `kernel` | `цөм` | Tiled kernel function |
| `requires` / `ensures` | `шаардана` / `батална` | Interval contracts |

5. **Bilingual Primitive Type Names:** `i8..i64` / `бүхэл8..бүхэл64`, `u8..u64` / `бүхэл8у..бүхэл64у`, `f16` / `бодит16`, `f32` / `бодит32`, `f64` / `бодит64`, `bf16` / `бф16`, `f8_e4m3` / `бодит8`, `i4` / `бүхэл4`, `trit` / `трит`, `bool` / `логик`, `string` / `мөр`.

---

## 2. Formal EBNF Grammar

```ebnf
Program      ::= { ModuleDecl } { ImportDecl } { Item } EOF ;
ModuleDecl   ::= "module" Path ";" ;
ImportDecl   ::= [ "pub" ] "import" ( Path | StringLit ) [ "as" Ident ] ";" ;
Item         ::= { Attr } ( FunctionDecl | ExternFnDecl | StructDecl | EnumDecl | TraitDecl | ImplDecl ) ;
Attr         ::= "@" Ident [ "(" [ ExprList ] ")" ] | "#[" "repr" "(" "C" ")" "]" ;
FunctionDecl ::= [ "pub" ] [ "extern" StringLit ] [ "kernel" ] "fn" Ident "(" [ ParamList ] ")"
                 [ "->" Type ] { Contract } Block ;
ExternFnDecl ::= "extern" StringLit "fn" Ident "(" [ ParamList ] ")" [ "->" Type ] ";" ;
Contract     ::= ( "requires" | "ensures" ) Expr ;
ParamList    ::= Param { "," Param } [ "," ] ;
Param        ::= Ident ":" Type ;
StructDecl   ::= [ "pub" ] "struct" Ident "<" Ident ">" "{" [ FieldList ] "}" ;
EnumDecl     ::= [ "pub" ] "enum" Ident "<" Ident ">" "{" [ VariantList ] "}" ;
TraitDecl    ::= "trait" Ident "{" "fn" Ident "(" Ident ":" "Self" ")" "->" "Self" ";" "}" ;
ImplDecl     ::= "impl" Ident "for" Type "{" { FunctionDecl } "}" ;
Block        ::= "{" { Stmt } "}" ;
Stmt         ::= LetStmt | AssignStmt | IfStmt | WhileStmt | LoopStmt | ForStmt
               | ReturnStmt | BreakStmt | ContinueStmt | Expr ";" ;
LetStmt      ::= "let" [ "mut" ] Ident [ ":" Type ] "=" Expr ";" ;
AssignStmt   ::= Ident "=" Expr ";" ;
IfStmt       ::= "if" Expr Block [ "else" ( IfStmt | Block ) ] ;
WhileStmt    ::= "while" Expr Block ;
LoopStmt     ::= "loop" Block ;
ForStmt      ::= "for" Ident "in" Expr Block ;
ReturnStmt   ::= "return" [ Expr ] ";" ;
Type         ::= "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64"
               | "f16" | "f32" | "f64" | "bf16" | "f8_e4m3" | "i4" | "trit"
               | "bool" | "string" | "()" | "Allocator" | "Channel" "<" Type ">"
               | "Vec" "<" Type ">" | "Map" "<" Type "," Type ">" | "Set" "<" Type ">"
               | "Option" "<" Type ">" | "Result" "<" Type ">"
               | "Tensor" "<" Type "," "[" IntLit "," IntLit "]" ">" | "TensorDyn"
               | "SIMD" "<" Type "," IntLit ">" | Ident ;
```

---

## 3. Static Type System & Tensor Shape Algebra

1. **Strong Static Typing:** No implicit integer-to-float or signed-to-unsigned coercions. Explicit casts use `f64(x)`, `i64(x)`, etc.
2. **Checked Integer Arithmetic:** All `i64` additions, subtractions, multiplications, and divisions check overflow and divide-by-zero in AST interpreter, MNBC VM, and LLVM/AOT (`@llvm.sadd.with.overflow.i64` + `@llvm.trap()`).
3. **Static Rank-2 Tensor Algebra:** `Tensor<f64, [M, K]> @ Tensor<f64, [K, N]>` produces `Tensor<f64, [M, N]>`. Mismatched inner dimensions are rejected statically at compile time.
4. **Dynamic Tensor (`TensorDyn`):** Bounded ranks `1..=4` with runtime shape compatibility verification.
5. **String Semantics:** UTF-8 immutable strings. Concatenation uses `std::collections::append` over `Vec<u8>` and `std::string::from_bytes`.

---

## 4. Ownership, Bounded `move` & Device Placement

1. **Value Semantics:** Primitive scalars and small aggregates copy deterministically.
2. **Bounded Explicit Immutable `move`:** Supported for local/parameter `string`, rank-2 `Tensor`, and `TensorDyn` values. Post-move use is rejected statically before execution.
3. **Device Placement:** Bindings may annotate `@cpu` or `@gpu` placement and allocate via `Allocator` handles (`std::mem::stack|arena|heap|gpu|ram`).
4. **Persistent GPU Memory Contract:** `mn-gpu` enforces caching slab reuse (`0` per-step device reallocations after warmup), explicit H2D/D2H transfer accounting, and OOM guards (see `docs/GPU_CAPABILITY_CONTRACT.md`).

---

## 5. Automatic Differentiation (`grad`, `jvp`, `vjp`)

- Reverse-mode `grad(f)(x)` computes scalar/tensor gradients via reverse accumulation through the verified HIR/autodiff graph.
- Forward-mode `jvp(f)(x, v)` propagates directional tangents.
- Reverse-mode `vjp(f)(x, cotangent)` computes vector-Jacobian products.
- `std::ad::freeze(x)` detaches a tensor or scalar from gradient tracking (stop-gradient).

---

## 6. C ABI, FFI & Wasm Stability

- `extern "C"` functions map exact fixed-width scalars (`int8_t..int64_t`, `uint8_t..uint64_t`, `float`, `double`, `bool`, `void`).
- `#[repr(C)]` / `@repr_c` structs emit layout-compatible C99 `typedef struct` declarations.
- Slices cross the C ABI boundary via `mn_slice_u8_t` (`{ const uint8_t* ptr; int64_t len; }`) and `mn_slice_i64_t` (`{ const int64_t* ptr; int64_t len; }`).
- Wasm Component Model bindings emit `.wit`, `.mjs`, and standalone `.wasm` validated against Node.js ESM.

---

## 7. Concurrency & Determinism

- `Channel<i64>` (`std::sync` / `std::channel`) provides bounded FIFO message passing with deterministic close signaling.
- Distributed Data Parallel (`mn-ai::ddp`) uses deterministic rank-ordered TCP Ring-AllReduce and Tree-AllReduce so all participating ranks produce bit-identical reduced gradients.

---

## 8. Structured Error & Trap Codes

All failures return structured `Result` diagnostics (zero panic-based user input handling):
- `E_UTF8`: Invalid UTF-8 source byte sequence.
- `E_PARSE`: Syntax or lexical error.
- `E_TYPE`: Type mismatch or invalid operand/argument type.
- `E_SHAPE`: Static or dynamic tensor dimension mismatch.
- `E_MUT`: Assignment to immutable binding.
- `E_UNREACHABLE`: Statement after unconditional `return`/`break`/`continue`.
- `E_OVERFLOW`: Checked integer arithmetic overflow.
- `E_DIV_ZERO`: Division by zero.
- `E_INDEX`: Out-of-bounds sequence/slice/tensor access.
- `E_ASSERT`: Failed runtime assertion (`std::core::assert` / `std::test`).
- `E_LIMIT` / `E_ALLOCATION`: Fuel, source-size, depth, or memory pool exhaustion.

## Verified Entry-Point Example

```mn
функц main() {
    хувьсагч x: бүхэл64 = 20;
    хувьсагч y: бүхэл64 = 22;
    хэвлэх(x + y);
}
```
