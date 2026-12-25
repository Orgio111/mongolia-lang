//! ABI extraction and scalar type mapping for `extern "C"` Mongolia modules.
use mn_core::frontend::{parse, parse_foreign_imports, ForeignImport, Function, Type};

#[derive(Clone, Debug)]
pub struct FfiModule {
    pub name: String,
    pub exports: Vec<Function>,
    pub imports: Vec<Function>,
    pub foreign_imports: Vec<ForeignImport>,
}

impl FfiModule {
    pub fn from_source(module_name: &str, source: &str) -> Result<Self, String> {
        let foreign_imports =
            parse_foreign_imports(source).map_err(|e| format!("{}: {}", e.code, e.detail))?;
        let program = parse(source).map_err(|e| format!("{}: {}", e.code, e.detail))?;
        let mut exports = Vec::new();
        let mut imports = Vec::new();
        for f in program {
            if f.meta.abi.as_deref() == Some("C") {
                if f.meta.is_extern_decl {
                    imports.push(f);
                } else {
                    exports.push(f);
                }
            }
        }
        Ok(Self {
            name: sanitize_ident(module_name),
            exports,
            imports,
            foreign_imports,
        })
    }
}

pub fn sanitize_ident(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        out.insert_str(0, "mn_");
    }
    out
}

pub fn is_supported_abi_type(ty: &Type) -> bool {
    matches!(
        ty,
        Type::I8
            | Type::I16
            | Type::I32
            | Type::I64
            | Type::U8
            | Type::U16
            | Type::U32
            | Type::U64
            | Type::F32
            | Type::F64
            | Type::Bool
            | Type::Unit
    )
}
