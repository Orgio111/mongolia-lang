# Source language · 0.4.0-dev.3

SPEC.md and LANGUAGE_SPECIFICATION_UPDATE.md retain scalar, tensor and conversion semantics. The following productions extend the Phase 12 grammar. Quoted words also accept their documented Mongolian spellings. Types and library module contracts are in GENERICS_SPECIFICATION.md, TRAIT_SYSTEM_SPECIFICATION.md, MODULE_SYSTEM_SPECIFICATION.md and COLLECTIONS_SPECIFICATION.md.

```ebnf
unit       = [ "module" path ";" ], { [ "pub" ] "import" path [ "as" identifier ] ";" }, { item } ;
path       = identifier, { "::", identifier } ;
item       = [ "pub" ], ( function | record | sum ) | trait | implementation ;
function   = "fn", identifier, [ "<", parameter, [ ":", traitName ], ">" ], signature, block ;
record     = "struct", name, "<", parameter, ">", "{", field, ":", parameter, [ "," ], "}" ;
sum        = "enum", name, "<", parameter, ">", "{", variant, "(", parameter, ")", ",", variant, "(", parameter, ")", [ "," ], "}" ;
trait      = "trait", name, "{", "fn", method, "(", identifier, ":", "Self", ")", "->", "Self", ";", "}" ;
implementation = "impl", traitName, "for", scalar, "{", function, "}" ;
call       = path, [ "<", scalarOrParameter, ">" ], "(", [ arguments ], ")" ;
array      = "[", [ expression, { ",", expression } ], "]" ;
match      = "match", local, "{", arm, ",", arm, [ "," ], "}" ;
arm        = variant, "(", binder, ")", "=>", handler, "(", binder, ")" ;
each       = "for", binder, "in", expression, "{", handler, "(", binder, ")", ";", "}" ;
tryBinding = "let", name, [ ":", "i64" ], "=", expression, "?", ";" ;
```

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
