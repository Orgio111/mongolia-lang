#![forbid(unsafe_code)]
//! Canonical typed HIR lowered from `mn_core::frontend::Program`.
//! Normalizes English and Mongolian Cyrillic syntax to a single canonical form
//! with deterministic textual emission and lossless round-trip parsing.

use mn_core::frontend::{AdAttr, Expr, ExprKind, Function, Placement, Program, Stmt, Type};
use std::fmt::Write;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HirType {
    I64,
    F64,
    F32,
    BF16,
    F16,
    F8,
    I4,
    Trit,
    Bool,
    Str,
    Unit,
    Tensor {
        rows: usize,
        cols: usize,
        dtype: String,
    },
    TensorDyn,
    Simd(usize),
    Named(String),
}

impl HirType {
    pub fn from_ast(ty: &Type) -> Self {
        match ty {
            Type::I8
            | Type::I16
            | Type::I32
            | Type::I64
            | Type::U8
            | Type::U16
            | Type::U32
            | Type::U64 => Self::I64,
            Type::F64 => Self::F64,
            Type::F32 => Self::F32,
            Type::BF16 => Self::BF16,
            Type::F16 => Self::F16,
            Type::F8E4M3 => Self::F8,
            Type::I4 => Self::I4,
            Type::Trit => Self::Trit,
            Type::Bool => Self::Bool,
            Type::String => Self::Str,
            Type::Unit => Self::Unit,
            Type::Tensor(r, c) => Self::Tensor {
                rows: *r,
                cols: *c,
                dtype: "f64".into(),
            },
            Type::TensorBF16(r, c) => Self::Tensor {
                rows: *r,
                cols: *c,
                dtype: "bf16".into(),
            },
            Type::TensorFP16(r, c) => Self::Tensor {
                rows: *r,
                cols: *c,
                dtype: "f16".into(),
            },
            Type::TensorDyn => Self::TensorDyn,
            Type::Simd(n) => Self::Simd(*n),
            other => Self::Named(format!("{other:?}")),
        }
    }

    pub fn format_canon(&self) -> String {
        match self {
            Self::I64 => "i64".into(),
            Self::F64 => "f64".into(),
            Self::F32 => "f32".into(),
            Self::BF16 => "bf16".into(),
            Self::F16 => "f16".into(),
            Self::F8 => "f8".into(),
            Self::I4 => "i4".into(),
            Self::Trit => "trit".into(),
            Self::Bool => "bool".into(),
            Self::Str => "str".into(),
            Self::Unit => "unit".into(),
            Self::Tensor { rows, cols, dtype } => format!("tensor<{dtype},{rows}x{cols}>"),
            Self::TensorDyn => "tensor_dyn".into(),
            Self::Simd(n) => format!("simd<{n}>"),
            Self::Named(s) => format!("named<{}>", s.replace(' ', "")),
        }
    }

    pub fn parse_canon(s: &str) -> Result<Self, String> {
        match s {
            "i64" => Ok(Self::I64),
            "f64" => Ok(Self::F64),
            "f32" => Ok(Self::F32),
            "bf16" => Ok(Self::BF16),
            "f16" => Ok(Self::F16),
            "f8" => Ok(Self::F8),
            "i4" => Ok(Self::I4),
            "trit" => Ok(Self::Trit),
            "bool" => Ok(Self::Bool),
            "str" => Ok(Self::Str),
            "unit" => Ok(Self::Unit),
            "tensor_dyn" => Ok(Self::TensorDyn),
            _ if s.starts_with("tensor<") && s.ends_with('>') => {
                let inner = &s[7..s.len() - 1];
                let (dtype, dims) = inner
                    .split_once(',')
                    .ok_or_else(|| format!("invalid tensor type: {s}"))?;
                let (r, c) = dims
                    .split_once('x')
                    .ok_or_else(|| format!("invalid tensor dims: {s}"))?;
                Ok(Self::Tensor {
                    rows: r.parse().map_err(|_| format!("bad rows: {s}"))?,
                    cols: c.parse().map_err(|_| format!("bad cols: {s}"))?,
                    dtype: dtype.into(),
                })
            }
            _ if s.starts_with("simd<") && s.ends_with('>') => {
                let n = s[5..s.len() - 1]
                    .parse()
                    .map_err(|_| format!("bad simd width: {s}"))?;
                Ok(Self::Simd(n))
            }
            _ if s.starts_with("named<") && s.ends_with('>') => {
                Ok(Self::Named(s[6..s.len() - 1].into()))
            }
            _ => Err(format!("unknown HIR type: {s}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum HirExpr {
    Int(i64),
    FloatBits(u64),
    Bool(bool),
    Str(String),
    Var(String),
    Neg(Box<HirExpr>),
    Not(Box<HirExpr>),
    Binary(char, Box<HirExpr>, Box<HirExpr>),
    Call(String, Vec<HirExpr>),
    TensorLit(Vec<Vec<HirExpr>>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum HirStmt {
    Let {
        name: String,
        mutable: bool,
        ty: Option<HirType>,
        placement: String,
        expr: HirExpr,
    },
    Assign {
        name: String,
        expr: HirExpr,
    },
    Print(HirExpr),
    Return(Option<HirExpr>),
    If {
        cond: HirExpr,
        then_body: Vec<HirStmt>,
        else_body: Vec<HirStmt>,
    },
    While {
        cond: HirExpr,
        body: Vec<HirStmt>,
    },
    Expr(HirExpr),
}

#[derive(Clone, Debug, PartialEq)]
pub struct HirFn {
    pub name: String,
    pub params: Vec<(String, HirType)>,
    pub result: HirType,
    pub is_extern: bool,
    pub tile: Option<(usize, usize)>,
    pub ad_mode: String,
    pub body: Vec<HirStmt>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HirModule {
    pub version: u32,
    pub functions: Vec<HirFn>,
}

fn placement_name(p: Placement) -> &'static str {
    match p {
        Placement::Default => "default",
        Placement::Stack => "stack",
        Placement::Arena => "arena",
        Placement::Heap => "heap",
        Placement::Gpu => "gpu",
        Placement::Ram => "ram",
    }
}

fn ad_name(a: Option<AdAttr>) -> &'static str {
    match a {
        None => "none",
        Some(AdAttr::Grad) => "grad",
        Some(AdAttr::NoGrad) => "no_grad",
        Some(AdAttr::Checkpoint) => "checkpoint",
        Some(AdAttr::Freeze) => "freeze",
    }
}

fn lower_expr(expr: &Expr) -> HirExpr {
    match &expr.kind {
        ExprKind::Int(v) => HirExpr::Int(*v),
        ExprKind::Float(v) => HirExpr::FloatBits(v.to_bits()),
        ExprKind::Bool(v) => HirExpr::Bool(*v),
        ExprKind::Str(s) => HirExpr::Str(s.clone()),
        ExprKind::Var(name) => HirExpr::Var(name.clone()),
        ExprKind::Move(inner) => lower_expr(inner),
        ExprKind::Neg(inner) => HirExpr::Neg(Box::new(lower_expr(inner))),
        ExprKind::Not(inner) => HirExpr::Not(Box::new(lower_expr(inner))),
        ExprKind::Binary(op, l, r) => {
            HirExpr::Binary(*op, Box::new(lower_expr(l)), Box::new(lower_expr(r)))
        }
        ExprKind::Call(name, args) => {
            HirExpr::Call(name.clone(), args.iter().map(lower_expr).collect())
        }
        ExprKind::Cast(_, inner) => lower_expr(inner),
        ExprKind::Tensor(rows) => HirExpr::TensorLit(
            rows.iter()
                .map(|r| r.iter().map(lower_expr).collect())
                .collect(),
        ),
        ExprKind::Builtin(b, args) => HirExpr::Call(
            format!("__builtin_{b:?}"),
            args.iter().map(lower_expr).collect(),
        ),
        other => HirExpr::Str(format!("{other:?}")),
    }
}

fn lower_stmt(stmt: &Stmt) -> HirStmt {
    match stmt {
        Stmt::Let(n, ty, e) => HirStmt::Let {
            name: n.clone(),
            mutable: false,
            ty: ty.as_ref().map(HirType::from_ast),
            placement: "default".into(),
            expr: lower_expr(e),
        },
        Stmt::MutLet(n, ty, e) => HirStmt::Let {
            name: n.clone(),
            mutable: true,
            ty: ty.as_ref().map(HirType::from_ast),
            placement: "default".into(),
            expr: lower_expr(e),
        },
        Stmt::PlacedLet {
            mutable,
            placement,
            name,
            ty,
            expr,
            ..
        } => HirStmt::Let {
            name: name.clone(),
            mutable: *mutable,
            ty: ty.as_ref().map(HirType::from_ast),
            placement: placement_name(*placement).into(),
            expr: lower_expr(expr),
        },
        Stmt::TryLet(n, ty, e) => HirStmt::Let {
            name: n.clone(),
            mutable: false,
            ty: ty.as_ref().map(HirType::from_ast),
            placement: "default".into(),
            expr: lower_expr(e),
        },
        Stmt::Assign(n, e, _) => HirStmt::Assign {
            name: n.clone(),
            expr: lower_expr(e),
        },
        Stmt::Print(e) => HirStmt::Print(lower_expr(e)),
        Stmt::Return(e) => HirStmt::Return(e.as_ref().map(lower_expr)),
        Stmt::If {
            condition,
            then_body,
            else_body,
            ..
        } => HirStmt::If {
            cond: lower_expr(condition),
            then_body: then_body.iter().map(lower_stmt).collect(),
            else_body: else_body
                .as_ref()
                .map(|b| b.iter().map(lower_stmt).collect())
                .unwrap_or_default(),
        },
        Stmt::While {
            condition, body, ..
        } => HirStmt::While {
            cond: lower_expr(condition),
            body: body.iter().map(lower_stmt).collect(),
        },
        Stmt::For { binder, body, .. } => HirStmt::While {
            cond: HirExpr::Var(binder.clone()),
            body: body.iter().map(lower_stmt).collect(),
        },
        Stmt::Expr(e) => HirStmt::Expr(lower_expr(e)),
        Stmt::Each(e, n) => HirStmt::Expr(HirExpr::Call(n.clone(), vec![lower_expr(e)])),
        Stmt::Break(_) => HirStmt::Expr(HirExpr::Var("__break".into())),
        Stmt::Continue(_) => HirStmt::Expr(HirExpr::Var("__continue".into())),
        Stmt::Spawn { body, .. } => HirStmt::If {
            cond: HirExpr::Bool(true),
            then_body: body.iter().map(lower_stmt).collect(),
            else_body: Vec::new(),
        },
    }
}

fn lower_fn(f: &Function) -> HirFn {
    HirFn {
        name: f.name.clone(),
        params: f
            .params
            .iter()
            .map(|(n, t)| (n.clone(), HirType::from_ast(t)))
            .collect(),
        result: HirType::from_ast(&f.result),
        is_extern: f.meta.is_extern_decl,
        tile: f.meta.kernel_tile,
        ad_mode: ad_name(f.meta.ad_attr).into(),
        body: f.body.iter().map(lower_stmt).collect(),
    }
}

/// Lower a validated or parsed AST `Program` into canonical `HirModule`.
pub fn lower_hir(program: &Program) -> HirModule {
    HirModule {
        version: 1,
        functions: program.iter().map(lower_fn).collect(),
    }
}

fn fmt_expr(e: &HirExpr) -> String {
    match e {
        HirExpr::Int(v) => format!("int({v})"),
        HirExpr::FloatBits(b) => format!("f64({b:016x})"),
        HirExpr::Bool(b) => format!("bool({b})"),
        HirExpr::Str(s) => {
            let mut hex = String::with_capacity(s.len() * 2);
            for byte in s.bytes() {
                let _ = write!(hex, "{byte:02x}");
            }
            format!("str({hex})")
        }
        HirExpr::Var(n) => format!("var({n})"),
        HirExpr::Neg(x) => format!("neg({})", fmt_expr(x)),
        HirExpr::Not(x) => format!("not({})", fmt_expr(x)),
        HirExpr::Binary(op, l, r) => format!("bin({op},{},{})", fmt_expr(l), fmt_expr(r)),
        HirExpr::Call(n, args) => {
            let a = args.iter().map(fmt_expr).collect::<Vec<_>>().join(",");
            format!("call({n};[{a}])")
        }
        HirExpr::TensorLit(rows) => {
            let rs = rows
                .iter()
                .map(|r| r.iter().map(fmt_expr).collect::<Vec<_>>().join(","))
                .collect::<Vec<_>>()
                .join("|");
            format!("tensor({rs})")
        }
    }
}

fn fmt_stmt(out: &mut String, s: &HirStmt, indent: usize) {
    let pad = "  ".repeat(indent);
    match s {
        HirStmt::Let {
            name,
            mutable,
            ty,
            placement,
            expr,
        } => {
            let t = ty.as_ref().map_or("_".into(), HirType::format_canon);
            let m = if *mutable { "mut" } else { "imm" };
            let _ = writeln!(
                out,
                "{pad}let {m} {name} : {t} @{placement} = {}",
                fmt_expr(expr)
            );
        }
        HirStmt::Assign { name, expr } => {
            let _ = writeln!(out, "{pad}assign {name} = {}", fmt_expr(expr));
        }
        HirStmt::Print(e) => {
            let _ = writeln!(out, "{pad}print {}", fmt_expr(e));
        }
        HirStmt::Return(Some(e)) => {
            let _ = writeln!(out, "{pad}return {}", fmt_expr(e));
        }
        HirStmt::Return(None) => {
            let _ = writeln!(out, "{pad}return");
        }
        HirStmt::Expr(e) => {
            let _ = writeln!(out, "{pad}expr {}", fmt_expr(e));
        }
        HirStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            let _ = writeln!(out, "{pad}if {} {{", fmt_expr(cond));
            for st in then_body {
                fmt_stmt(out, st, indent + 1);
            }
            if !else_body.is_empty() {
                let _ = writeln!(out, "{pad}}} else {{");
                for st in else_body {
                    fmt_stmt(out, st, indent + 1);
                }
            }
            let _ = writeln!(out, "{pad}}}");
        }
        HirStmt::While { cond, body } => {
            let _ = writeln!(out, "{pad}while {} {{", fmt_expr(cond));
            for st in body {
                fmt_stmt(out, st, indent + 1);
            }
            let _ = writeln!(out, "{pad}}}");
        }
    }
}

/// Emit deterministic, canonical textual HIR.
pub fn emit_hir(module: &HirModule) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "mn.hir v{}", module.version);
    for f in &module.functions {
        let params = f
            .params
            .iter()
            .map(|(n, t)| format!("{n}:{}", t.format_canon()))
            .collect::<Vec<_>>()
            .join(",");
        let tile = f.tile.map_or("none".into(), |(m, n)| format!("{m}x{n}"));
        let _ = writeln!(
            out,
            "fn {} ({params}) -> {} extern={} tile={tile} ad={} {{",
            f.name,
            f.result.format_canon(),
            f.is_extern,
            f.ad_mode
        );
        for s in &f.body {
            fmt_stmt(&mut out, s, 1);
        }
        let _ = writeln!(out, "}}");
    }
    out
}

fn split_top_level(s: &str, sep: char) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut bracket = 0usize;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '[' => bracket += 1,
            ']' => bracket = bracket.saturating_sub(1),
            c if c == sep && depth == 0 && bracket == 0 => {
                out.push(&s[start..i]);
                start = i + c.len_utf8();
            }
            _ => {}
        }
    }
    if start <= s.len() && !s.is_empty() {
        out.push(&s[start..]);
    }
    out
}

fn parse_expr(s: &str) -> Result<HirExpr, String> {
    let s = s.trim();
    if let Some(v) = s.strip_prefix("int(").and_then(|x| x.strip_suffix(')')) {
        return Ok(HirExpr::Int(
            v.parse().map_err(|_| format!("bad int: {s}"))?,
        ));
    }
    if let Some(v) = s.strip_prefix("f64(").and_then(|x| x.strip_suffix(')')) {
        return Ok(HirExpr::FloatBits(
            u64::from_str_radix(v, 16).map_err(|_| format!("bad f64 bits: {s}"))?,
        ));
    }
    if let Some(v) = s.strip_prefix("bool(").and_then(|x| x.strip_suffix(')')) {
        return Ok(HirExpr::Bool(match v {
            "true" => true,
            "false" => false,
            _ => return Err(format!("bad bool: {s}")),
        }));
    }
    if let Some(v) = s.strip_prefix("str(").and_then(|x| x.strip_suffix(')')) {
        if v.len() % 2 != 0 {
            return Err(format!("odd hex str: {s}"));
        }
        let mut bytes = Vec::with_capacity(v.len() / 2);
        for i in (0..v.len()).step_by(2) {
            bytes.push(
                u8::from_str_radix(&v[i..i + 2], 16).map_err(|_| format!("bad str hex: {s}"))?,
            );
        }
        let text = String::from_utf8(bytes).map_err(|_| format!("bad utf8 str: {s}"))?;
        return Ok(HirExpr::Str(text));
    }
    if let Some(v) = s.strip_prefix("var(").and_then(|x| x.strip_suffix(')')) {
        return Ok(HirExpr::Var(v.into()));
    }
    if let Some(v) = s.strip_prefix("neg(").and_then(|x| x.strip_suffix(')')) {
        return Ok(HirExpr::Neg(Box::new(parse_expr(v)?)));
    }
    if let Some(v) = s.strip_prefix("not(").and_then(|x| x.strip_suffix(')')) {
        return Ok(HirExpr::Not(Box::new(parse_expr(v)?)));
    }
    if let Some(v) = s.strip_prefix("bin(").and_then(|x| x.strip_suffix(')')) {
        let mut chars = v.chars();
        let op = chars.next().ok_or_else(|| format!("missing op: {s}"))?;
        let rest = v[op.len_utf8()..]
            .strip_prefix(',')
            .ok_or_else(|| format!("missing comma in bin: {s}"))?;
        let parts = split_top_level(rest, ',');
        if parts.len() != 2 {
            return Err(format!("bin expects 2 operands: {s}"));
        }
        return Ok(HirExpr::Binary(
            op,
            Box::new(parse_expr(parts[0])?),
            Box::new(parse_expr(parts[1])?),
        ));
    }
    if let Some(v) = s.strip_prefix("call(").and_then(|x| x.strip_suffix(')')) {
        let (name, rest) = v.split_once(";[").ok_or_else(|| format!("bad call: {s}"))?;
        let inner = rest
            .strip_suffix(']')
            .ok_or_else(|| format!("bad call args: {s}"))?;
        let args = if inner.is_empty() {
            Vec::new()
        } else {
            split_top_level(inner, ',')
                .into_iter()
                .map(parse_expr)
                .collect::<Result<Vec<_>, _>>()?
        };
        return Ok(HirExpr::Call(name.into(), args));
    }
    if let Some(v) = s.strip_prefix("tensor(").and_then(|x| x.strip_suffix(')')) {
        if v.is_empty() {
            return Ok(HirExpr::TensorLit(Vec::new()));
        }
        let mut rows = Vec::new();
        for row in split_top_level(v, '|') {
            let elems = split_top_level(row, ',')
                .into_iter()
                .map(parse_expr)
                .collect::<Result<Vec<_>, _>>()?;
            rows.push(elems);
        }
        return Ok(HirExpr::TensorLit(rows));
    }
    Err(format!("invalid HIR expr: {s}"))
}

fn parse_block(lines: &[&str], idx: &mut usize) -> Result<Vec<HirStmt>, String> {
    let mut stmts = Vec::new();
    while *idx < lines.len() {
        let line = lines[*idx].trim();
        if line == "}" || line == "} else {" {
            break;
        }
        *idx += 1;
        if let Some(rest) = line.strip_prefix("let ") {
            let (lhs, rhs) = rest
                .split_once(" = ")
                .ok_or_else(|| format!("bad let: {line}"))?;
            let toks: Vec<&str> = lhs.split_whitespace().collect();
            if toks.len() != 5 || toks[2] != ":" || !toks[4].starts_with('@') {
                return Err(format!("bad let header: {line}"));
            }
            let mutable = toks[0] == "mut";
            let name = toks[1].into();
            let ty = if toks[3] == "_" {
                None
            } else {
                Some(HirType::parse_canon(toks[3])?)
            };
            let placement = toks[4][1..].into();
            stmts.push(HirStmt::Let {
                name,
                mutable,
                ty,
                placement,
                expr: parse_expr(rhs)?,
            });
        } else if let Some(rest) = line.strip_prefix("assign ") {
            let (n, rhs) = rest
                .split_once(" = ")
                .ok_or_else(|| format!("bad assign: {line}"))?;
            stmts.push(HirStmt::Assign {
                name: n.trim().into(),
                expr: parse_expr(rhs)?,
            });
        } else if let Some(rest) = line.strip_prefix("print ") {
            stmts.push(HirStmt::Print(parse_expr(rest)?));
        } else if line == "return" {
            stmts.push(HirStmt::Return(None));
        } else if let Some(rest) = line.strip_prefix("return ") {
            stmts.push(HirStmt::Return(Some(parse_expr(rest)?)));
        } else if let Some(rest) = line.strip_prefix("expr ") {
            stmts.push(HirStmt::Expr(parse_expr(rest)?));
        } else if let Some(rest) = line.strip_prefix("if ").and_then(|x| x.strip_suffix(" {")) {
            let cond = parse_expr(rest)?;
            let then_body = parse_block(lines, idx)?;
            let mut else_body = Vec::new();
            if *idx < lines.len() && lines[*idx].trim() == "} else {" {
                *idx += 1;
                else_body = parse_block(lines, idx)?;
            }
            if *idx >= lines.len() || lines[*idx].trim() != "}" {
                return Err("unclosed if block".into());
            }
            *idx += 1;
            stmts.push(HirStmt::If {
                cond,
                then_body,
                else_body,
            });
        } else if let Some(rest) = line
            .strip_prefix("while ")
            .and_then(|x| x.strip_suffix(" {"))
        {
            let cond = parse_expr(rest)?;
            let body = parse_block(lines, idx)?;
            if *idx >= lines.len() || lines[*idx].trim() != "}" {
                return Err("unclosed while block".into());
            }
            *idx += 1;
            stmts.push(HirStmt::While { cond, body });
        } else if !line.is_empty() {
            return Err(format!("unexpected HIR stmt: {line}"));
        }
    }
    Ok(stmts)
}

/// Parse textual HIR produced by `emit_hir` back into `HirModule`.
pub fn parse_hir(text: &str) -> Result<HirModule, String> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Err("empty HIR".into());
    }
    let version = lines[0]
        .trim()
        .strip_prefix("mn.hir v")
        .ok_or("missing mn.hir header")?
        .parse()
        .map_err(|_| "bad HIR version")?;
    let mut idx = 1;
    let mut functions = Vec::new();
    while idx < lines.len() {
        let line = lines[idx].trim();
        if line.is_empty() {
            idx += 1;
            continue;
        }
        let header = line
            .strip_prefix("fn ")
            .and_then(|x| x.strip_suffix(" {"))
            .ok_or_else(|| format!("bad fn header: {line}"))?;
        let (name, rest) = header
            .split_once(" (")
            .ok_or_else(|| format!("missing params: {line}"))?;
        let (params_s, tail) = rest
            .split_once(") -> ")
            .ok_or_else(|| format!("missing return type: {line}"))?;
        let mut params = Vec::new();
        if !params_s.is_empty() {
            for p in params_s.split(',') {
                let (pn, pt) = p.split_once(':').ok_or_else(|| format!("bad param: {p}"))?;
                params.push((pn.into(), HirType::parse_canon(pt)?));
            }
        }
        let parts: Vec<&str> = tail.split_whitespace().collect();
        if parts.len() != 4 {
            return Err(format!("bad fn attrs: {line}"));
        }
        let result = HirType::parse_canon(parts[0])?;
        let is_extern = parts[1].strip_prefix("extern=") == Some("true");
        let tile = match parts[2].strip_prefix("tile=") {
            Some("none") => None,
            Some(d) => {
                let (m, n) = d.split_once('x').ok_or_else(|| format!("bad tile: {d}"))?;
                Some((
                    m.parse().map_err(|_| "bad tile m")?,
                    n.parse().map_err(|_| "bad tile n")?,
                ))
            }
            None => return Err(format!("missing tile attr: {line}")),
        };
        let ad_mode = parts[3]
            .strip_prefix("ad=")
            .ok_or_else(|| format!("missing ad attr: {line}"))?
            .into();
        idx += 1;
        let body = parse_block(&lines, &mut idx)?;
        if idx >= lines.len() || lines[idx].trim() != "}" {
            return Err(format!("unclosed fn {name}"));
        }
        idx += 1;
        functions.push(HirFn {
            name: name.into(),
            params,
            result,
            is_extern,
            tile,
            ad_mode,
            body,
        });
    }
    Ok(HirModule { version, functions })
}
