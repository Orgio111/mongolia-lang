# Source language · 0.4.0-dev.3

SPEC.md and LANGUAGE_SPECIFICATION_UPDATE.md retain scalar, tensor and conversion semantics. The following productions extend the Phase 12 grammar. Quoted words also accept their documented Mongolian spellings. Types and library module contracts are in GENERICS_SPECIFICATION.md, TRAIT_SYSTEM_SPECIFICATION.md, MODULE_SYSTEM_SPECIFICATION.md and COLLECTIONS_SPECIFICATION.md.

```ebnf
unit       = [ "module" path ";" ], { [ "pub" ] "import" path [ "as" identifier ] ";" }, { item } ;
path       = identifier, { "::", identifier } ;
item       = [ "pub" ], ( function | record | sum ) | trait | implementation ;
function   = "fn", identifier, [ "<", genericParameter, { ",", genericParameter }, ">" ], signature, block ;
genericParameter = identifier, [ ":", traitName ] ;
record     = "struct", name, "<", parameter, ">", "{", field, ":", parameter,
            { ",", field, ":", parameter }, [ "," ], "}" ;
sum        = "enum", name, "<", parameter, ">", "{", variant, "(", parameter, ")", ",", variant, "(", parameter, ")", [ "," ], "}" ;
trait      = "trait", name, "{", "fn", method, "(", identifier, ":", "Self", ")", "->", "Self", ";", "}" ;
implementation = "impl", traitName, "for", scalar, "{", function, "}" ;
call       = path, [ "<", scalar, { ",", scalar }, ">" ], "(", [ arguments ], ")" ;
array      = "[", [ expression, { ",", expression } ], "]" ;
match      = "match", local, "{", arm, ",", arm, [ "," ], "}" ;
arm        = variant, "(", binder, ")", "=>", handler, "(", binder, ")" ;
each       = "for", binder, "in", expression, "{", handler, "(", binder, ")", ";", "}" ;
tryBinding = "let", name, [ ":", "i64" ], "=", expression, "?", ";" ;
```

## C02 bounded control flow

The accepted C02 subset adds ordinary control-flow statements alongside the existing callback-shaped `each` form:

```text
if condition { statements } else { statements }
for item in sequence { statements }
break;
continue;
```

Aliases are equivalent: `if`/`хэрэв`, `else`/`үгүйбол`, `for`/`бүр`, `in`/`дотор`, `break`/`зогсох`, and `continue`/`үргэлжлэх`. Conditions require `bool`; `for` sources are supported integer arrays/vectors; each body has a lexical scope; and a loop may execute zero times. `break` and `continue` target the nearest loop. Scalar `==` is supported for equal-typed `i64`, `f64`, `bool`, and `string` operands. Direct recursion and path-sensitive return checking are supported under existing resource limits.

`loop`, closures, ownership, and native/MLIR lowering for this control flow remain deferred. See `C02_SEMANTIC_AMENDMENT.md` and `C02_ACCEPTANCE_DECISION.md` for the bounded contract and evidence. N04 adds bounded mutable bindings, assignment, and `while` below.

## N04 bounded mutable bindings, assignment, and while

`let mut name [: Type] = expr;` (Mongolian `хувьсагч өөрчлөгдөх`) declares a binding that may be reassigned by `name = expr;`. Only `let mut` locals are assignable: immutable lets, parameters, and `for` binders report `E_IMMUTABLE`; the assigned value must match the declared type exactly (literals may narrow within range). Assignment writes the nearest visible binding and restores a binding after `move`. It is a statement, not an expression.

`while condition { statements }` (Mongolian `зуур`) re-evaluates its `bool` condition before each iteration, may run zero times, and creates a fresh lexical scope per iteration (loop-carried state lives in outer `mut` bindings). `break`/`continue` target the nearest `for` or `while` loop. `move` stays rejected inside `while` bodies. Reference runtime, MNVM, and MNBC 10 (opcode 48 `AssignAt`) agree; MLIR/native lowering rejects `while`/`AssignAt`, and AD rejects them as control flow. Closures, generic collections, the `loop` keyword form, and parameter mutation remain unsupported. See `SPEC.md` (N04 section) for the full contract.

## C04 bounded independent scalar function generics

C04 permits one or two independent scalar parameters on a function. Each parameter specializes over `i64`, `f64`, `bool`, and `string` independently. Inference uses exact ordered argument types, while explicit selection supplies the complete ordered list:

```mn
fn choose<A,B>(first:A, second:B)->A { return first; }
fn main() { print(choose<i64,string>(21, "unused")); }
```

One parameter produces four concrete bodies; two parameters produce sixteen. Generic bodies are parsed and checked for every admitted specialization before linking. Duplicate parameters and more than two parameters are rejected. There is no numeric coercion, runtime erasure, vtable dispatch, associated type, blanket implementation, or generic mixed-layout record in this subset. Existing one-parameter local unary trait bounds remain valid and filter the selected scalar slot. See `C04_SEMANTIC_AMENDMENT.md` and `C04_ACCEPTANCE_DECISION.md`.

## C03 bounded nominal records

C03 extends `struct` declarations to one through sixteen named fields. A declaration has one scalar type parameter, and every field uses that same parameter. `Name::new(a, b, ...)` requires exactly one scalar argument per declared field; named access such as `value.field` returns the immutable scalar at that declaration-order position. English `struct` and Mongolian `бүтэц` forms are semantically identical. Empty records, duplicate fields, unknown fields, mixed field types, recursive records, tuples, and arbitrary enum layouts are rejected.

Reference execution, MNVM execution, and MNBC v5 round trips are qualified for this bounded record subset. MNBC v1–v4 remain decodable for legacy single-field records and binary enums. Native/MLIR lowering of C03 multi-field values remains explicitly unsupported and must return a diagnostic rather than silently changing representation. See `C03_SEMANTIC_AMENDMENT.md` and `C03_ACCEPTANCE_DECISION.md` for the normative bounded contract and evidence.

## C05 bounded explicit immutable move

`move` / `шилжүүлэх` is implemented as an explicit transfer for a local or parameter binding whose type is `string` or rank-2 `Tensor<f64,[M,N]>`. The reference runtime consumes the binding without cloning it; a later read or second move reports `E_MOVE`. Ordinary reads retain their existing copy semantics. Move expressions are rejected in branches and loops, while function argument and return transfers are supported. Reference, optimized and unoptimized MNVM, and MNBC round-trip execution are qualified for this subset. MNBC version 6 uses opcode 37 (`Take`), and versions 1–5 reject move images.

This bounded feature does not implement mutation, borrowing, references, views, lifetimes, implicit moves, collection ownership, unsafe code, or general Rust-like ownership. General ownership/borrowing remains partial and unsupported outside this exact transfer subset. MLIR and automatic differentiation explicitly reject move expressions in their current contracts.

A function implementation of a trait is concrete. Each arm must reference its own binder. A leading nested bracket introduces a tensor literal. Array elements have type i64; [] has length zero. Postfix field selection binds tighter than arithmetic. The prior arithmetic precedence and evaluation order hold. A nominal type argument is a scalar or the enclosing scalar parameter. Aggregate names and library function names are identifiers. Qualified names traverse explicit module aliases or select local associated functions.

| English | Mongolian | Context |
|---|---|---|
| module, as | модуль, гэж | Module header, import alias |
| fn, pub, import | функц, нийтийн, импорт | Declarations |
| struct, enum, trait, impl | бүтэц, тоочилт, шинж, хэрэгжүүлэх | Type and trait declarations |
| for, in | бүр, дотор | Implementation and iteration |
| Self, match | Өөрөө, тохируулах | Trait signature and enum expression |

Terminology is provisional. Contextual words remain usable as ordinary identifiers where the grammar permits. Type spelling in standard containers is shared across both syntaxes. See examples/phase13 for executable English and Mongolian projects.

Phase 14 admits named, statically resolved derivative calls. AD_API_REFERENCE.md defines call syntax and seed types. AUTODIFF_SPECIFICATION.md defines the accepted mathematical domain.

Phase 15 adds the embedded std::nn module. Its source uses existing language operations and derivative syntax. The training file formats are external to the language.

Phase 16 changes the available compiler output. The executable source grammar, numerical semantics and MNBC versions follow the Phase 15 specification. The optional MLIR legality rules apply at backend selection only.

Phase 18 native CPU optimization levels, strict floating-point defaults and the optional fused matmul contract are specified in CPU_OPTIMIZATION_SPECIFICATION.md. See PHASE_18_REPORT.md for local verification and performance scope.
