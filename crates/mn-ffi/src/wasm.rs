//! Pure-Rust WebAssembly 1.0 binary module emitter (`\0asm\x01\0\0\0`).
//! Compiles exported numeric `extern "C"` functions directly into runnable `.wasm` bytes.
use crate::abi::FfiModule;
use mn_core::frontend::{Expr, ExprKind, Function, Stmt, Type};
use std::collections::HashMap;

const VAL_I32: u8 = 0x7F;
const VAL_I64: u8 = 0x7E;
const VAL_F32: u8 = 0x7D;
const VAL_F64: u8 = 0x7C;

fn wasm_val_type(ty: &Type) -> Result<u8, String> {
    Ok(match ty {
        Type::I8 | Type::I16 | Type::I32 | Type::U8 | Type::U16 | Type::U32 | Type::Bool => VAL_I32,
        Type::I64 | Type::U64 => VAL_I64,
        Type::F32 => VAL_F32,
        Type::F64 => VAL_F64,
        other => return Err(format!("unsupported Wasm type {other:?}")),
    })
}

fn push_uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn push_sleb(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        if !done {
            byte |= 0x80;
        }
        out.push(byte);
        if done {
            break;
        }
    }
}

fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_uleb(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

fn push_name(out: &mut Vec<u8>, s: &str) {
    push_uleb(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

pub fn emit_wasm(module: &FfiModule) -> Result<Vec<u8>, String> {
    let mut fn_indices = HashMap::new();
    let mut fn_returns = HashMap::new();
    for (idx, f) in module.exports.iter().enumerate() {
        fn_indices.insert(f.name.as_str(), idx as u32);
        let vt = if f.result == Type::Unit {
            None
        } else {
            Some(wasm_val_type(&f.result)?)
        };
        fn_returns.insert(f.name.as_str(), vt);
    }

    let mut wasm = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];

    // Type section (id=1)
    let mut type_sec = Vec::new();
    push_uleb(&mut type_sec, module.exports.len() as u64);
    for f in &module.exports {
        type_sec.push(0x60);
        push_uleb(&mut type_sec, f.params.len() as u64);
        for (_, t) in &f.params {
            type_sec.push(wasm_val_type(t)?);
        }
        if f.result == Type::Unit {
            type_sec.push(0x00);
        } else {
            type_sec.push(0x01);
            type_sec.push(wasm_val_type(&f.result)?);
        }
    }
    push_section(&mut wasm, 1, &type_sec);

    // Function section (id=3)
    let mut func_sec = Vec::new();
    push_uleb(&mut func_sec, module.exports.len() as u64);
    for idx in 0..module.exports.len() {
        push_uleb(&mut func_sec, idx as u64);
    }
    push_section(&mut wasm, 3, &func_sec);

    // Export section (id=7)
    let mut export_sec = Vec::new();
    push_uleb(&mut export_sec, module.exports.len() as u64);
    for (idx, f) in module.exports.iter().enumerate() {
        push_name(&mut export_sec, &f.name);
        export_sec.push(0x00); // func export
        push_uleb(&mut export_sec, idx as u64);
    }
    push_section(&mut wasm, 7, &export_sec);

    // Code section (id=10)
    let mut code_sec = Vec::new();
    push_uleb(&mut code_sec, module.exports.len() as u64);
    for f in &module.exports {
        let body = compile_function(f, &fn_indices, &fn_returns)?;
        push_uleb(&mut code_sec, body.len() as u64);
        code_sec.extend_from_slice(&body);
    }
    push_section(&mut wasm, 10, &code_sec);

    Ok(wasm)
}

struct FnCompiler<'a> {
    fn_indices: &'a HashMap<&'a str, u32>,
    fn_returns: &'a HashMap<&'a str, Option<u8>>,
    locals: HashMap<String, (u32, u8)>,
    extra_locals: Vec<u8>,
    param_count: u32,
    code: Vec<u8>,
}

impl<'a> FnCompiler<'a> {
    fn alloc_local(&mut self, name: &str, vtype: u8) -> u32 {
        if let Some(&(idx, _)) = self.locals.get(name) {
            return idx;
        }
        let idx = self.param_count + self.extra_locals.len() as u32;
        self.extra_locals.push(vtype);
        self.locals.insert(name.to_owned(), (idx, vtype));
        idx
    }

    fn infer_vtype(&self, expr: &Expr) -> Result<u8, String> {
        Ok(match &expr.kind {
            ExprKind::Int(_) => VAL_I64,
            ExprKind::Float(_) => VAL_F64,
            ExprKind::Bool(_) => VAL_I32,
            ExprKind::Var(n) => self
                .locals
                .get(n)
                .map(|(_, t)| *t)
                .ok_or_else(|| format!("unknown local '{n}' in Wasm emitter"))?,
            ExprKind::Cast(t, _) => wasm_val_type(t)?,
            ExprKind::Neg(x) => self.infer_vtype(x)?,
            ExprKind::Not(_) => VAL_I32,
            ExprKind::Binary(op, l, _) => match op {
                '=' | 'n' | '<' | 'l' | '>' | 'g' | '&' | '|' => VAL_I32,
                _ => self.infer_vtype(l)?,
            },
            ExprKind::Call(_, _) => VAL_I64,
            other => {
                return Err(format!(
                    "unsupported expr for Wasm type inference: {other:?}"
                ))
            }
        })
    }

    fn emit_stmts(&mut self, stmts: &[Stmt]) -> Result<(), String> {
        for stmt in stmts {
            match stmt {
                Stmt::Let(name, ann, expr)
                | Stmt::MutLet(name, ann, expr)
                | Stmt::PlacedLet {
                    name,
                    ty: ann,
                    expr,
                    ..
                } => {
                    let vt = match ann {
                        Some(t) => wasm_val_type(t)?,
                        None => self.infer_vtype(expr)?,
                    };
                    self.emit_expr(expr, Some(vt))?;
                    let idx = self.alloc_local(name, vt);
                    self.code.push(0x21); // local.set
                    push_uleb(&mut self.code, idx as u64);
                }
                Stmt::Assign(name, expr, _) => {
                    let (idx, vt) = self
                        .locals
                        .get(name)
                        .copied()
                        .ok_or_else(|| format!("undefined local '{name}' in Wasm emitter"))?;
                    self.emit_expr(expr, Some(vt))?;
                    self.code.push(0x21);
                    push_uleb(&mut self.code, idx as u64);
                }
                Stmt::If {
                    condition,
                    then_body,
                    else_body,
                    ..
                } => {
                    self.emit_expr(condition, Some(VAL_I32))?;
                    self.code.push(0x04); // if
                    self.code.push(0x40); // void block type
                    self.emit_stmts(then_body)?;
                    if let Some(eb) = else_body {
                        self.code.push(0x05); // else
                        self.emit_stmts(eb)?;
                    }
                    self.code.push(0x0B); // end
                }
                Stmt::While {
                    condition, body, ..
                } => {
                    self.code.push(0x02); // block (exit)
                    self.code.push(0x40);
                    self.code.push(0x03); // loop (head)
                    self.code.push(0x40);
                    self.emit_expr(condition, Some(VAL_I32))?;
                    self.code.push(0x45); // i32.eqz
                    self.code.push(0x0D); // br_if 1 (exit)
                    self.code.push(0x01);
                    self.emit_stmts(body)?;
                    self.code.push(0x0C); // br 0 (loop)
                    self.code.push(0x00);
                    self.code.push(0x0B); // end loop
                    self.code.push(0x0B); // end block
                }
                Stmt::Return(Some(expr)) => {
                    self.emit_expr(expr, None)?;
                    self.code.push(0x0F); // return
                }
                Stmt::Return(None) => {
                    self.code.push(0x0F);
                }
                Stmt::Expr(expr) => {
                    self.emit_expr(expr, None)?;
                    self.code.push(0x1A); // drop
                }
                other => return Err(format!("unsupported stmt in Wasm emitter: {other:?}")),
            }
        }
        Ok(())
    }

    fn emit_expr(&mut self, expr: &Expr, hint: Option<u8>) -> Result<u8, String> {
        Ok(match &expr.kind {
            ExprKind::Int(v) => {
                if hint == Some(VAL_I32) {
                    self.code.push(0x41); // i32.const
                    push_sleb(&mut self.code, *v);
                    VAL_I32
                } else {
                    self.code.push(0x42); // i64.const
                    push_sleb(&mut self.code, *v);
                    VAL_I64
                }
            }
            ExprKind::Float(v) => {
                if hint == Some(VAL_F32) {
                    self.code.push(0x43); // f32.const
                    self.code.extend_from_slice(&(*v as f32).to_le_bytes());
                    VAL_F32
                } else {
                    self.code.push(0x44); // f64.const
                    self.code.extend_from_slice(&v.to_le_bytes());
                    VAL_F64
                }
            }
            ExprKind::Bool(b) => {
                self.code.push(0x41); // i32.const
                self.code.push(if *b { 1 } else { 0 });
                VAL_I32
            }
            ExprKind::Var(n) => {
                let (idx, vt) = self
                    .locals
                    .get(n)
                    .copied()
                    .ok_or_else(|| format!("undefined var '{n}' in Wasm emitter"))?;
                self.code.push(0x20); // local.get
                push_uleb(&mut self.code, idx as u64);
                vt
            }
            ExprKind::Neg(inner) => {
                let vt = self.infer_vtype(inner)?;
                match vt {
                    VAL_I64 => {
                        self.code.push(0x42);
                        self.code.push(0x00);
                        self.emit_expr(inner, Some(VAL_I64))?;
                        self.code.push(0x7D); // i64.sub
                    }
                    VAL_I32 => {
                        self.code.push(0x41);
                        self.code.push(0x00);
                        self.emit_expr(inner, Some(VAL_I32))?;
                        self.code.push(0x6B); // i32.sub
                    }
                    VAL_F64 => {
                        self.emit_expr(inner, Some(VAL_F64))?;
                        self.code.push(0x9A); // f64.neg
                    }
                    VAL_F32 => {
                        self.emit_expr(inner, Some(VAL_F32))?;
                        self.code.push(0x8C); // f32.neg
                    }
                    _ => return Err("unsupported neg type in Wasm".into()),
                }
                vt
            }
            ExprKind::Not(inner) => {
                self.emit_expr(inner, Some(VAL_I32))?;
                self.code.push(0x45); // i32.eqz
                VAL_I32
            }
            ExprKind::Cast(to, inner) => {
                let target = wasm_val_type(to)?;
                let from = self.emit_expr(inner, None)?;
                match (from, target) {
                    (a, b) if a == b => {}
                    (VAL_I64, VAL_F64) => self.code.push(0xB9), // f64.convert_i64_s
                    (VAL_F64, VAL_I64) => self.code.push(0xB0), // i64.trunc_f64_s
                    (VAL_I32, VAL_I64) => self.code.push(0xAC), // i64.extend_i32_s
                    (VAL_I64, VAL_I32) => self.code.push(0xA7), // i32.wrap_i64
                    (VAL_I32, VAL_F64) => self.code.push(0xB7), // f64.convert_i32_s
                    (VAL_F64, VAL_I32) => self.code.push(0xAA), // i32.trunc_f64_s
                    (VAL_F32, VAL_F64) => self.code.push(0xBB), // f64.promote_f32
                    (VAL_F64, VAL_F32) => self.code.push(0xB6), // f32.demote_f64
                    _ => return Err("unsupported Wasm cast".into()),
                }
                target
            }
            ExprKind::Call(name, args) => {
                let Some(&idx) = self.fn_indices.get(name.as_str()) else {
                    return Err(format!("unknown callee '{name}' in Wasm emitter"));
                };
                for a in args {
                    self.emit_expr(a, None)?;
                }
                self.code.push(0x10); // call
                push_uleb(&mut self.code, idx as u64);
                self.fn_returns
                    .get(name.as_str())
                    .copied()
                    .flatten()
                    .unwrap_or(VAL_I64)
            }
            ExprKind::Binary(op, l, r) => {
                let lt = self.emit_expr(l, None)?;
                let _rt = self.emit_expr(r, Some(lt))?;
                match (lt, op) {
                    (VAL_I64, '+') => {
                        self.code.push(0x7C);
                        VAL_I64
                    }
                    (VAL_I64, '-') => {
                        self.code.push(0x7D);
                        VAL_I64
                    }
                    (VAL_I64, '*') => {
                        self.code.push(0x7E);
                        VAL_I64
                    }
                    (VAL_I64, '/') => {
                        self.code.push(0x7F);
                        VAL_I64
                    }
                    (VAL_I64, '=') => {
                        self.code.push(0x51);
                        VAL_I32
                    }
                    (VAL_I64, 'n') => {
                        self.code.push(0x52);
                        VAL_I32
                    }
                    (VAL_I64, '<') => {
                        self.code.push(0x53);
                        VAL_I32
                    }
                    (VAL_I64, 'g') => {
                        self.code.push(0x59);
                        VAL_I32
                    }
                    (VAL_I64, '>') => {
                        self.code.push(0x55);
                        VAL_I32
                    }
                    (VAL_I64, 'l') => {
                        self.code.push(0x57);
                        VAL_I32
                    }
                    (VAL_I32, '+') => {
                        self.code.push(0x6A);
                        VAL_I32
                    }
                    (VAL_I32, '-') => {
                        self.code.push(0x6B);
                        VAL_I32
                    }
                    (VAL_I32, '*') => {
                        self.code.push(0x6C);
                        VAL_I32
                    }
                    (VAL_I32, '/') => {
                        self.code.push(0x6D);
                        VAL_I32
                    }
                    (VAL_I32, '=') => {
                        self.code.push(0x46);
                        VAL_I32
                    }
                    (VAL_I32, 'n') => {
                        self.code.push(0x47);
                        VAL_I32
                    }
                    (VAL_I32, '<') => {
                        self.code.push(0x48);
                        VAL_I32
                    }
                    (VAL_I32, '>') => {
                        self.code.push(0x4A);
                        VAL_I32
                    }
                    (VAL_I32, 'l') => {
                        self.code.push(0x4C);
                        VAL_I32
                    }
                    (VAL_I32, 'g') => {
                        self.code.push(0x4E);
                        VAL_I32
                    }
                    (VAL_I32, '&') => {
                        self.code.push(0x71);
                        VAL_I32
                    }
                    (VAL_I32, '|') => {
                        self.code.push(0x72);
                        VAL_I32
                    }
                    (VAL_F64, '+') => {
                        self.code.push(0xA0);
                        VAL_F64
                    }
                    (VAL_F64, '-') => {
                        self.code.push(0xA1);
                        VAL_F64
                    }
                    (VAL_F64, '*') => {
                        self.code.push(0xA2);
                        VAL_F64
                    }
                    (VAL_F64, '/') => {
                        self.code.push(0xA3);
                        VAL_F64
                    }
                    (VAL_F64, '=') => {
                        self.code.push(0x61);
                        VAL_I32
                    }
                    (VAL_F64, 'n') => {
                        self.code.push(0x62);
                        VAL_I32
                    }
                    (VAL_F64, '<') => {
                        self.code.push(0x63);
                        VAL_I32
                    }
                    (VAL_F64, '>') => {
                        self.code.push(0x64);
                        VAL_I32
                    }
                    (VAL_F64, 'l') => {
                        self.code.push(0x65);
                        VAL_I32
                    }
                    (VAL_F64, 'g') => {
                        self.code.push(0x66);
                        VAL_I32
                    }
                    (VAL_F32, '+') => {
                        self.code.push(0x92);
                        VAL_F32
                    }
                    (VAL_F32, '-') => {
                        self.code.push(0x93);
                        VAL_F32
                    }
                    (VAL_F32, '*') => {
                        self.code.push(0x94);
                        VAL_F32
                    }
                    (VAL_F32, '/') => {
                        self.code.push(0x95);
                        VAL_F32
                    }
                    _ => return Err(format!("unsupported Wasm binary op '{op}' on type {lt:#x}")),
                }
            }
            other => return Err(format!("unsupported expr in Wasm emitter: {other:?}")),
        })
    }
}

fn compile_function(
    f: &Function,
    fn_indices: &HashMap<&str, u32>,
    fn_returns: &HashMap<&str, Option<u8>>,
) -> Result<Vec<u8>, String> {
    let mut locals = HashMap::new();
    for (idx, (p, t)) in f.params.iter().enumerate() {
        locals.insert(p.clone(), (idx as u32, wasm_val_type(t)?));
    }
    let mut compiler = FnCompiler {
        fn_indices,
        fn_returns,
        locals,
        extra_locals: Vec::new(),
        param_count: f.params.len() as u32,
        code: Vec::new(),
    };
    compiler.emit_stmts(&f.body)?;
    if f.result != Type::Unit && !matches!(compiler.code.last(), Some(0x0F)) {
        compiler.code.push(0x00); // unreachable fallback for verifier
    }
    compiler.code.push(0x0B); // end function

    let mut body = Vec::new();
    push_uleb(&mut body, compiler.extra_locals.len() as u64);
    for vt in compiler.extra_locals {
        body.push(0x01);
        body.push(vt);
    }
    body.extend_from_slice(&compiler.code);
    Ok(body)
}
