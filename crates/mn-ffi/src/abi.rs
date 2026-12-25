//! ABI extraction and scalar/struct/slice type mapping for `extern "C"` Mongolia modules.
use mn_core::frontend::{parse, parse_foreign_imports, ForeignImport, Function, Type};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReprCStruct {
    pub name: String,
    pub fields: Vec<(String, Type)>,
}

#[derive(Clone, Debug)]
pub struct FfiModule {
    pub name: String,
    pub exports: Vec<Function>,
    pub imports: Vec<Function>,
    pub foreign_imports: Vec<ForeignImport>,
    pub repr_c_structs: Vec<ReprCStruct>,
}

fn parse_field_type(raw: &str) -> Result<Type, String> {
    Ok(match raw.trim() {
        "i8" | "бүхэл8" => Type::I8,
        "i16" | "бүхэл16" => Type::I16,
        "i32" | "бүхэл32" => Type::I32,
        "i64" | "бүхэл64" => Type::I64,
        "u8" | "бүхэл8у" => Type::U8,
        "u16" | "бүхэл16у" => Type::U16,
        "u32" | "бүхэл32у" => Type::U32,
        "u64" | "бүхэл64у" => Type::U64,
        "f32" | "бодит32" => Type::F32,
        "f64" | "бодит64" => Type::F64,
        "bool" | "логик" => Type::Bool,
        "Vec<u8>" | "Vec<бүхэл8у>" => Type::VectorU8,
        "Vec<i64>" | "Vec<бүхэл64>" => Type::VectorI64,
        other => return Err(format!("unsupported #[repr(C)] field type '{other}'")),
    })
}

fn extract_repr_c_structs(source: &str) -> Result<(Vec<ReprCStruct>, String), String> {
    let mut structs = Vec::new();
    let mut cleaned = String::with_capacity(source.len());
    let mut pending_repr_c = false;
    let mut skipping_struct = false;
    let mut current_name = String::new();
    let mut current_body = String::new();

    for line in source.lines() {
        let trimmed = line.trim();
        if trimmed == "#[repr(C)]" || trimmed == "@repr_c" {
            pending_repr_c = true;
            continue;
        }
        if pending_repr_c && (trimmed.starts_with("struct ") || trimmed.starts_with("бүтэц "))
        {
            pending_repr_c = false;
            let rest = trimmed
                .strip_prefix("struct ")
                .or_else(|| trimmed.strip_prefix("бүтэц "))
                .unwrap_or("");
            if let Some((nm, after)) = rest.split_once('{') {
                current_name = nm.trim().to_owned();
                current_body.clear();
                if let Some((inner, _)) = after.split_once('}') {
                    current_body.push_str(inner);
                    structs.push(build_struct(&current_name, &current_body)?);
                } else {
                    current_body.push_str(after);
                    current_body.push('\n');
                    skipping_struct = true;
                }
                continue;
            }
        }
        if skipping_struct {
            if let Some((inner, _)) = trimmed.split_once('}') {
                current_body.push_str(inner);
                structs.push(build_struct(&current_name, &current_body)?);
                skipping_struct = false;
            } else {
                current_body.push_str(trimmed);
                current_body.push('\n');
            }
            continue;
        }
        pending_repr_c = false;
        cleaned.push_str(line);
        cleaned.push('\n');
    }
    Ok((structs, cleaned))
}

fn build_struct(name: &str, body: &str) -> Result<ReprCStruct, String> {
    let mut fields = Vec::new();
    for part in body.split([',', ';', '\n']) {
        let item = part.trim();
        if item.is_empty() {
            continue;
        }
        let (fname, fty) = item
            .split_once(':')
            .ok_or_else(|| format!("malformed #[repr(C)] field '{item}' in {name}"))?;
        fields.push((fname.trim().to_owned(), parse_field_type(fty)?));
    }
    Ok(ReprCStruct {
        name: sanitize_ident(name),
        fields,
    })
}

impl FfiModule {
    pub fn from_source(module_name: &str, source: &str) -> Result<Self, String> {
        let (repr_c_structs, core_src) = extract_repr_c_structs(source)?;
        let foreign_imports =
            parse_foreign_imports(&core_src).map_err(|e| format!("{}: {}", e.code, e.detail))?;
        let program = parse(&core_src).map_err(|e| format!("{}: {}", e.code, e.detail))?;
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
            repr_c_structs,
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
            | Type::VectorU8
            | Type::VectorI64
    )
}
