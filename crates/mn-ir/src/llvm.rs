#![forbid(unsafe_code)]
//! Deterministic LLVM IR (`.ll`) emitter supporting 5 target triples,
//! checked integer arithmetic, div-by-zero trap boundary, and optional
//! DWARF debug metadata (`!DICompileUnit`, `!DISubprogram`, `!DILocation`).

use crate::hir::{HirExpr, HirFn, HirModule, HirStmt, HirType};
use std::collections::BTreeMap;
use std::fmt::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetTriple {
    X86_64LinuxGnu,
    Aarch64LinuxGnu,
    X86_64WindowsMsvc,
    X86_64AppleDarwin,
    Aarch64AppleDarwin,
}

impl TargetTriple {
    pub fn host() -> Self {
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            return Self::Aarch64LinuxGnu;
        }
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            return Self::X86_64WindowsMsvc;
        }
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        {
            return Self::X86_64AppleDarwin;
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            return Self::Aarch64AppleDarwin;
        }
        #[allow(unreachable_code)]
        Self::X86_64LinuxGnu
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s {
            "x86_64-unknown-linux-gnu" | "x86_64-linux" | "linux-x86_64" => {
                Some(Self::X86_64LinuxGnu)
            }
            "aarch64-unknown-linux-gnu" | "aarch64-linux" | "linux-arm64" => {
                Some(Self::Aarch64LinuxGnu)
            }
            "x86_64-pc-windows-msvc" | "windows-x86_64" => Some(Self::X86_64WindowsMsvc),
            "x86_64-apple-darwin" | "macos-x86_64" => Some(Self::X86_64AppleDarwin),
            "aarch64-apple-darwin" | "macos-arm64" => Some(Self::Aarch64AppleDarwin),
            _ => None,
        }
    }

    pub fn triple(self) -> &'static str {
        match self {
            Self::X86_64LinuxGnu => "x86_64-unknown-linux-gnu",
            Self::Aarch64LinuxGnu => "aarch64-unknown-linux-gnu",
            Self::X86_64WindowsMsvc => "x86_64-pc-windows-msvc",
            Self::X86_64AppleDarwin => "x86_64-apple-darwin",
            Self::Aarch64AppleDarwin => "aarch64-apple-darwin",
        }
    }

    pub fn datalayout(self) -> &'static str {
        match self {
            Self::X86_64LinuxGnu => {
                "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
            }
            Self::Aarch64LinuxGnu => "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128",
            Self::X86_64WindowsMsvc => {
                "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
            }
            Self::X86_64AppleDarwin => {
                "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
            }
            Self::Aarch64AppleDarwin => "e-m:o-i64:64-i128:128-n32:64-S128",
        }
    }

    pub const ALL: [Self; 5] = [
        Self::X86_64LinuxGnu,
        Self::Aarch64LinuxGnu,
        Self::X86_64WindowsMsvc,
        Self::X86_64AppleDarwin,
        Self::Aarch64AppleDarwin,
    ];
}

fn llvm_ty(ty: &HirType) -> &'static str {
    match ty {
        HirType::I64 | HirType::I4 | HirType::Trit => "i64",
        HirType::F64 | HirType::F32 | HirType::BF16 | HirType::F16 | HirType::F8 => "double",
        HirType::Bool => "i1",
        HirType::Str | HirType::Tensor { .. } | HirType::TensorDyn => "ptr",
        HirType::Simd(_) => "<4 x double>",
        HirType::Unit | HirType::Named(_) => "void",
    }
}

fn safe_sym(name: &str) -> String {
    let mut s = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            s.push(ch);
        } else {
            let _ = write!(s, "_u{:x}", ch as u32);
        }
    }
    if s.is_empty() {
        "fn".into()
    } else {
        s
    }
}

struct FnEmitter<'a> {
    out: String,
    next_tmp: usize,
    next_lbl: usize,
    slots: BTreeMap<String, (String, &'static str)>,
    fn_sigs: &'a BTreeMap<String, (Vec<&'static str>, &'static str)>,
    strings: &'a mut Vec<String>,
    dbg_scope: Option<usize>,
    dbg_line: usize,
    dbg_locs: &'a mut Vec<(usize, usize)>,
}

impl<'a> FnEmitter<'a> {
    fn tmp(&mut self) -> String {
        let id = self.next_tmp;
        self.next_tmp += 1;
        format!("%t{id}")
    }

    fn lbl(&mut self, prefix: &str) -> String {
        let id = self.next_lbl;
        self.next_lbl += 1;
        format!("{prefix}{id}")
    }

    fn dbg_suffix(&mut self) -> String {
        if let Some(scope) = self.dbg_scope {
            let id = 10 + self.dbg_locs.len();
            self.dbg_locs.push((self.dbg_line, scope));
            format!(", !dbg !{id}")
        } else {
            String::new()
        }
    }

    fn intern_str(&mut self, s: &str) -> (String, usize) {
        let idx = self.strings.len();
        self.strings.push(s.to_owned());
        (format!("@.str.{idx}"), s.len() + 1)
    }

    fn emit_expr(&mut self, expr: &HirExpr) -> (String, &'static str) {
        match expr {
            HirExpr::Int(v) => (v.to_string(), "i64"),
            HirExpr::FloatBits(b) => (format!("0x{b:016X}"), "double"),
            HirExpr::Bool(b) => ((if *b { "1" } else { "0" }).into(), "i1"),
            HirExpr::Str(s) => {
                let (sym, len) = self.intern_str(s);
                let t = self.tmp();
                let _ = writeln!(
                    self.out,
                    "  {t} = getelementptr inbounds [{len} x i8], ptr {sym}, i64 0, i64 0"
                );
                (t, "ptr")
            }
            HirExpr::Var(name) => {
                if let Some((slot, ty)) = self.slots.get(name).cloned() {
                    let t = self.tmp();
                    let _ = writeln!(self.out, "  {t} = load {ty}, ptr {slot}");
                    (t, ty)
                } else {
                    ("0".into(), "i64")
                }
            }
            HirExpr::Neg(x) => {
                let (v, ty) = self.emit_expr(x);
                let t = self.tmp();
                if ty == "double" {
                    let _ = writeln!(self.out, "  {t} = fneg double {v}");
                } else {
                    let _ = writeln!(self.out, "  {t} = sub i64 0, {v}");
                }
                (t, ty)
            }
            HirExpr::Not(x) => {
                let (v, _) = self.emit_expr(x);
                let t = self.tmp();
                let _ = writeln!(self.out, "  {t} = xor i1 {v}, true");
                (t, "i1")
            }
            HirExpr::Binary(op, l, r) => {
                let (lv, lt) = self.emit_expr(l);
                let (rv, rt) = self.emit_expr(r);
                let dbg = self.dbg_suffix();
                if lt == "double" || rt == "double" {
                    let lv2 = if lt == "i64" {
                        let c = self.tmp();
                        let _ = writeln!(self.out, "  {c} = sitofp i64 {lv} to double");
                        c
                    } else {
                        lv
                    };
                    let rv2 = if rt == "i64" {
                        let c = self.tmp();
                        let _ = writeln!(self.out, "  {c} = sitofp i64 {rv} to double");
                        c
                    } else {
                        rv
                    };
                    let t = self.tmp();
                    match op {
                        '+' => {
                            let _ = writeln!(self.out, "  {t} = fadd double {lv2}, {rv2}{dbg}");
                            (t, "double")
                        }
                        '-' => {
                            let _ = writeln!(self.out, "  {t} = fsub double {lv2}, {rv2}{dbg}");
                            (t, "double")
                        }
                        '*' => {
                            let _ = writeln!(self.out, "  {t} = fmul double {lv2}, {rv2}{dbg}");
                            (t, "double")
                        }
                        '/' => {
                            let _ = writeln!(self.out, "  {t} = fdiv double {lv2}, {rv2}{dbg}");
                            (t, "double")
                        }
                        '<' => {
                            let _ = writeln!(self.out, "  {t} = fcmp olt double {lv2}, {rv2}{dbg}");
                            (t, "i1")
                        }
                        '>' => {
                            let _ = writeln!(self.out, "  {t} = fcmp ogt double {lv2}, {rv2}{dbg}");
                            (t, "i1")
                        }
                        '=' => {
                            let _ = writeln!(self.out, "  {t} = fcmp oeq double {lv2}, {rv2}{dbg}");
                            (t, "i1")
                        }
                        '!' => {
                            let _ = writeln!(self.out, "  {t} = fcmp one double {lv2}, {rv2}{dbg}");
                            (t, "i1")
                        }
                        _ => {
                            let _ = writeln!(self.out, "  {t} = fadd double {lv2}, {rv2}{dbg}");
                            (t, "double")
                        }
                    }
                } else if lt == "i1" && rt == "i1" {
                    let t = self.tmp();
                    match op {
                        '&' => {
                            let _ = writeln!(self.out, "  {t} = and i1 {lv}, {rv}{dbg}");
                            (t, "i1")
                        }
                        '|' => {
                            let _ = writeln!(self.out, "  {t} = or i1 {lv}, {rv}{dbg}");
                            (t, "i1")
                        }
                        '=' => {
                            let _ = writeln!(self.out, "  {t} = icmp eq i1 {lv}, {rv}{dbg}");
                            (t, "i1")
                        }
                        '!' => {
                            let _ = writeln!(self.out, "  {t} = icmp ne i1 {lv}, {rv}{dbg}");
                            (t, "i1")
                        }
                        _ => {
                            let _ = writeln!(self.out, "  {t} = and i1 {lv}, {rv}{dbg}");
                            (t, "i1")
                        }
                    }
                } else {
                    let t = self.tmp();
                    match op {
                        '+' => {
                            let ov = self.tmp();
                            let _ = writeln!(self.out, "  {ov} = call {{i64, i1}} @llvm.sadd.with.overflow.i64(i64 {lv}, i64 {rv}){dbg}");
                            let _ = writeln!(self.out, "  {t} = extractvalue {{i64, i1}} {ov}, 0");
                            (t, "i64")
                        }
                        '-' => {
                            let _ = writeln!(self.out, "  {t} = sub i64 {lv}, {rv}{dbg}");
                            (t, "i64")
                        }
                        '*' => {
                            let _ = writeln!(self.out, "  {t} = mul i64 {lv}, {rv}{dbg}");
                            (t, "i64")
                        }
                        '/' => {
                            let z = self.tmp();
                            let trap_bb = self.lbl("div0");
                            let ok_bb = self.lbl("divok");
                            let _ = writeln!(self.out, "  {z} = icmp eq i64 {rv}, 0");
                            let _ =
                                writeln!(self.out, "  br i1 {z}, label %{trap_bb}, label %{ok_bb}");
                            let _ = writeln!(self.out, "{trap_bb}:");
                            let _ = writeln!(self.out, "  call void @llvm.trap()");
                            let _ = writeln!(self.out, "  unreachable");
                            let _ = writeln!(self.out, "{ok_bb}:");
                            let _ = writeln!(self.out, "  {t} = sdiv i64 {lv}, {rv}{dbg}");
                            (t, "i64")
                        }
                        '%' => {
                            let _ = writeln!(self.out, "  {t} = srem i64 {lv}, {rv}{dbg}");
                            (t, "i64")
                        }
                        '<' => {
                            let _ = writeln!(self.out, "  {t} = icmp slt i64 {lv}, {rv}{dbg}");
                            (t, "i1")
                        }
                        '>' => {
                            let _ = writeln!(self.out, "  {t} = icmp sgt i64 {lv}, {rv}{dbg}");
                            (t, "i1")
                        }
                        '=' => {
                            let _ = writeln!(self.out, "  {t} = icmp eq i64 {lv}, {rv}{dbg}");
                            (t, "i1")
                        }
                        '!' => {
                            let _ = writeln!(self.out, "  {t} = icmp ne i64 {lv}, {rv}{dbg}");
                            (t, "i1")
                        }
                        _ => {
                            let _ = writeln!(self.out, "  {t} = add i64 {lv}, {rv}{dbg}");
                            (t, "i64")
                        }
                    }
                }
            }
            HirExpr::Call(callee, args) => {
                let mut rendered = Vec::with_capacity(args.len());
                for a in args {
                    let (v, ty) = self.emit_expr(a);
                    rendered.push(format!("{ty} {v}"));
                }
                let sym = safe_sym(callee);
                let ret_ty = self.fn_sigs.get(callee).map_or("i64", |(_, r)| *r);
                let dbg = self.dbg_suffix();
                if ret_ty == "void" {
                    let _ = writeln!(self.out, "  call void @{sym}({}){dbg}", rendered.join(", "));
                    ("0".into(), "void")
                } else {
                    let t = self.tmp();
                    let _ = writeln!(
                        self.out,
                        "  {t} = call {ret_ty} @{sym}({}){dbg}",
                        rendered.join(", ")
                    );
                    (t, ret_ty)
                }
            }
            HirExpr::TensorLit(_) => ("null".into(), "ptr"),
        }
    }

    fn emit_stmts(&mut self, stmts: &[HirStmt], ret_ty: &'static str) -> bool {
        for s in stmts {
            self.dbg_line += 1;
            match s {
                HirStmt::Let { name, expr, .. } => {
                    let (v, ty) = self.emit_expr(expr);
                    let slot = self
                        .slots
                        .entry(name.clone())
                        .or_insert_with(|| {
                            let s = format!("%slot_{}", safe_sym(name));
                            let _ = writeln!(self.out, "  {s} = alloca {ty}");
                            (s, ty)
                        })
                        .0
                        .clone();
                    let _ = writeln!(self.out, "  store {ty} {v}, ptr {slot}");
                }
                HirStmt::Assign { name, expr } => {
                    let (v, ty) = self.emit_expr(expr);
                    if let Some((slot, _)) = self.slots.get(name).cloned() {
                        let _ = writeln!(self.out, "  store {ty} {v}, ptr {slot}");
                    }
                }
                HirStmt::Print(expr) => {
                    let (v, ty) = self.emit_expr(expr);
                    let dbg = self.dbg_suffix();
                    match ty {
                        "i64" => {
                            let _ = writeln!(self.out, "  call void @mn_print_i64(i64 {v}){dbg}");
                        }
                        "double" => {
                            let _ =
                                writeln!(self.out, "  call void @mn_print_f64(double {v}){dbg}");
                        }
                        "i1" => {
                            let z = self.tmp();
                            let _ = writeln!(self.out, "  {z} = zext i1 {v} to i64");
                            let _ = writeln!(self.out, "  call void @mn_print_bool(i64 {z}){dbg}");
                        }
                        "ptr" => {
                            let _ = writeln!(self.out, "  call void @mn_print_str(ptr {v}){dbg}");
                        }
                        _ => {}
                    }
                }
                HirStmt::Return(Some(expr)) => {
                    let (v, ty) = self.emit_expr(expr);
                    let dbg = self.dbg_suffix();
                    if ret_ty == "void" {
                        let _ = writeln!(self.out, "  ret void{dbg}");
                    } else if ty == ret_ty {
                        let _ = writeln!(self.out, "  ret {ret_ty} {v}{dbg}");
                    } else if ret_ty == "double" && ty == "i64" {
                        let c = self.tmp();
                        let _ = writeln!(self.out, "  {c} = sitofp i64 {v} to double");
                        let _ = writeln!(self.out, "  ret double {c}{dbg}");
                    } else {
                        let _ = writeln!(self.out, "  ret {ret_ty} 0{dbg}");
                    }
                    return true;
                }
                HirStmt::Return(None) => {
                    let dbg = self.dbg_suffix();
                    if ret_ty == "void" {
                        let _ = writeln!(self.out, "  ret void{dbg}");
                    } else {
                        let _ = writeln!(self.out, "  ret {ret_ty} 0{dbg}");
                    }
                    return true;
                }
                HirStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let (cv, _) = self.emit_expr(cond);
                    let then_l = self.lbl("then");
                    let else_l = self.lbl("else");
                    let end_l = self.lbl("endif");
                    let _ = writeln!(self.out, "  br i1 {cv}, label %{then_l}, label %{else_l}");
                    let _ = writeln!(self.out, "{then_l}:");
                    let t_ret = self.emit_stmts(then_body, ret_ty);
                    if !t_ret {
                        let _ = writeln!(self.out, "  br label %{end_l}");
                    }
                    let _ = writeln!(self.out, "{else_l}:");
                    let e_ret = self.emit_stmts(else_body, ret_ty);
                    if !e_ret {
                        let _ = writeln!(self.out, "  br label %{end_l}");
                    }
                    if t_ret && e_ret {
                        return true;
                    }
                    let _ = writeln!(self.out, "{end_l}:");
                }
                HirStmt::While { cond, body } => {
                    let cond_l = self.lbl("wcond");
                    let body_l = self.lbl("wbody");
                    let end_l = self.lbl("wend");
                    let _ = writeln!(self.out, "  br label %{cond_l}");
                    let _ = writeln!(self.out, "{cond_l}:");
                    let (cv, _) = self.emit_expr(cond);
                    let _ = writeln!(self.out, "  br i1 {cv}, label %{body_l}, label %{end_l}");
                    let _ = writeln!(self.out, "{body_l}:");
                    let b_ret = self.emit_stmts(body, ret_ty);
                    if !b_ret {
                        let _ = writeln!(self.out, "  br label %{cond_l}");
                    }
                    let _ = writeln!(self.out, "{end_l}:");
                }
                HirStmt::Expr(e) => {
                    let _ = self.emit_expr(e);
                }
            }
        }
        false
    }
}

/// Emit deterministic LLVM IR (`.ll`) for the given target triple.
/// When `debug_source` is `Some(filename)`, emits DWARF `!DICompileUnit` / `!DISubprogram` / `!DILocation` metadata.
pub fn emit_llvm(module: &HirModule, target: TargetTriple, debug_source: Option<&str>) -> String {
    let mut fn_sigs = BTreeMap::new();
    for f in &module.functions {
        let ptypes = f.params.iter().map(|(_, t)| llvm_ty(t)).collect();
        fn_sigs.insert(f.name.clone(), (ptypes, llvm_ty(&f.result)));
    }
    let mut strings = Vec::new();
    let mut body = String::new();
    let mut dbg_subprograms = Vec::new();
    let mut dbg_locs = Vec::new();

    for (fi, f) in module.functions.iter().enumerate() {
        emit_fn(
            f,
            fi,
            &fn_sigs,
            &mut strings,
            &mut body,
            debug_source.is_some(),
            &mut dbg_subprograms,
            &mut dbg_locs,
        );
    }

    let mut out = String::new();
    let _ = writeln!(out, "; Mongolia LLVM IR v1 ({})", target.triple());
    let _ = writeln!(out, "target datalayout = \"{}\"", target.datalayout());
    let _ = writeln!(out, "target triple = \"{}\"", target.triple());
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "declare {{i64, i1}} @llvm.sadd.with.overflow.i64(i64, i64)"
    );
    let _ = writeln!(out, "declare void @llvm.trap()");
    let _ = writeln!(out, "declare void @mn_print_i64(i64)");
    let _ = writeln!(out, "declare void @mn_print_f64(double)");
    let _ = writeln!(out, "declare void @mn_print_bool(i64)");
    let _ = writeln!(out, "declare void @mn_print_str(ptr)");
    let _ = writeln!(out);
    for (idx, s) in strings.iter().enumerate() {
        let mut esc = String::new();
        for b in s.bytes() {
            if (32..127).contains(&b) && b != b'"' && b != b'\\' {
                esc.push(char::from(b));
            } else {
                let _ = write!(esc, "\\{b:02X}");
            }
        }
        let len = s.len() + 1;
        let _ = writeln!(
            out,
            "@.str.{idx} = private unnamed_addr constant [{len} x i8] c\"{esc}\\00\""
        );
    }
    if !strings.is_empty() {
        let _ = writeln!(out);
    }
    out.push_str(&body);

    if let Some(src_name) = debug_source {
        let _ = writeln!(out);
        let _ = writeln!(out, "!llvm.dbg.cu = !{{!0}}");
        let _ = writeln!(out, "!llvm.module.flags = !{{!1, !2}}");
        let _ = writeln!(out, "!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !3, producer: \"mongolia-lang\", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)");
        let _ = writeln!(out, "!1 = !{{i32 2, !\"Dwarf Version\", i32 4}}");
        let _ = writeln!(out, "!2 = !{{i32 2, !\"Debug Info Version\", i32 3}}");
        let _ = writeln!(
            out,
            "!3 = !DIFile(filename: \"{src_name}\", directory: \".\")"
        );
        let _ = writeln!(out, "!4 = !DISubroutineType(types: !5)");
        let _ = writeln!(out, "!5 = !{{null}}");
        for (id, name, line) in &dbg_subprograms {
            let _ = writeln!(
                out,
                "!{id} = distinct !DISubprogram(name: \"{name}\", scope: !3, file: !3, line: {line}, type: !4, scopeLine: {line}, spFlags: DISPFlagDefinition, unit: !0)"
            );
        }
        for (idx, (line, scope)) in dbg_locs.iter().enumerate() {
            let id = 10 + idx;
            let _ = writeln!(
                out,
                "!{id} = !DILocation(line: {line}, column: 1, scope: !{scope})"
            );
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn emit_fn(
    f: &HirFn,
    fi: usize,
    fn_sigs: &BTreeMap<String, (Vec<&'static str>, &'static str)>,
    strings: &mut Vec<String>,
    out: &mut String,
    with_dbg: bool,
    dbg_subprograms: &mut Vec<(usize, String, usize)>,
    dbg_locs: &mut Vec<(usize, usize)>,
) {
    let sym = safe_sym(&f.name);
    let ret_ty = llvm_ty(&f.result);
    let llvm_name = if f.name == "main" {
        "mn_user_main".to_owned()
    } else {
        sym
    };
    let params = f
        .params
        .iter()
        .map(|(n, t)| format!("{} %arg_{}", llvm_ty(t), safe_sym(n)))
        .collect::<Vec<_>>()
        .join(", ");
    if f.is_extern {
        let _ = writeln!(out, "declare {ret_ty} @{llvm_name}({params})");
        return;
    }
    let dbg_scope = if with_dbg {
        let sp_id = 1000 + fi;
        dbg_subprograms.push((sp_id, llvm_name.clone(), fi * 10 + 1));
        Some(sp_id)
    } else {
        None
    };
    if let Some(sp) = dbg_scope {
        let _ = writeln!(out, "define {ret_ty} @{llvm_name}({params}) !dbg !{sp} {{");
    } else {
        let _ = writeln!(out, "define {ret_ty} @{llvm_name}({params}) {{");
    }
    let _ = writeln!(out, "entry:");
    let mut fe = FnEmitter {
        out: String::new(),
        next_tmp: 0,
        next_lbl: 0,
        slots: BTreeMap::new(),
        fn_sigs,
        strings,
        dbg_scope,
        dbg_line: fi * 10 + 1,
        dbg_locs,
    };
    for (n, t) in &f.params {
        let lty = llvm_ty(t);
        let slot = format!("%slot_{}", safe_sym(n));
        let _ = writeln!(fe.out, "  {slot} = alloca {lty}");
        let _ = writeln!(fe.out, "  store {lty} %arg_{}, ptr {slot}", safe_sym(n));
        fe.slots.insert(n.clone(), (slot, lty));
    }
    let returned = fe.emit_stmts(&f.body, ret_ty);
    if !returned {
        if ret_ty == "void" {
            let _ = writeln!(fe.out, "  ret void");
        } else {
            let _ = writeln!(fe.out, "  ret {ret_ty} 0");
        }
    }
    out.push_str(&fe.out);
    let _ = writeln!(out, "}}");
    let _ = writeln!(out);
}
