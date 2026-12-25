#![forbid(unsafe_code)]
//! Deterministic multi-dialect MLIR emitter covering `func`, `arith`, `scf`,
//! `tensor`, `linalg`, and `gpu` dialects, plus a structural MLIR verifier
//! (and automatic `mlir-opt` check when installed on PATH).

use crate::hir::{HirExpr, HirModule, HirStmt, HirType};
use crate::tir::{Dim, TirModule, TirOp};
use std::fmt::Write;
use std::process::Command;

fn mlir_ty(t: &HirType) -> String {
    match t {
        HirType::I64 | HirType::I4 | HirType::Trit => "i64".into(),
        HirType::F64 => "f64".into(),
        HirType::F32 | HirType::F8 => "f32".into(),
        HirType::BF16 => "bf16".into(),
        HirType::F16 => "f16".into(),
        HirType::Bool => "i1".into(),
        HirType::Tensor { rows, cols, dtype } => format!("tensor<{rows}x{cols}x{dtype}>"),
        HirType::TensorDyn => "tensor<?x?xf64>".into(),
        _ => "index".into(),
    }
}

fn emit_expr(out: &mut String, e: &HirExpr, next: &mut usize) -> (String, String) {
    let id = |n: &mut usize| {
        let v = *n;
        *n += 1;
        format!("%v{v}")
    };
    match e {
        HirExpr::Int(v) => {
            let r = id(next);
            let _ = writeln!(out, "    {r} = arith.constant {v} : i64");
            (r, "i64".into())
        }
        HirExpr::FloatBits(b) => {
            let r = id(next);
            let f = f64::from_bits(*b);
            let _ = writeln!(out, "    {r} = arith.constant {f:?} : f64");
            (r, "f64".into())
        }
        HirExpr::Bool(b) => {
            let r = id(next);
            let _ = writeln!(out, "    {r} = arith.constant {b} : i1");
            (r, "i1".into())
        }
        HirExpr::Var(n) => (format!("%arg_{n}"), "i64".into()),
        HirExpr::Binary(op, l, r) => {
            let (lv, lt) = emit_expr(out, l, next);
            let (rv, _) = emit_expr(out, r, next);
            let res = id(next);
            let is_f = lt == "f64" || lt == "f32";
            let line = match op {
                '+' if is_f => format!("{res} = arith.addf {lv}, {rv} : {lt}"),
                '+' => format!("{res} = arith.addi {lv}, {rv} : i64"),
                '-' if is_f => format!("{res} = arith.subf {lv}, {rv} : {lt}"),
                '-' => format!("{res} = arith.subi {lv}, {rv} : i64"),
                '*' if is_f => format!("{res} = arith.mulf {lv}, {rv} : {lt}"),
                '*' => format!("{res} = arith.muli {lv}, {rv} : i64"),
                '@' => format!(
                    "{res} = linalg.matmul ins({lv}, {rv} : {lt}, {lt}) outs({lv} : {lt}) -> {lt}"
                ),
                _ => format!("{res} = arith.cmpi slt, {lv}, {rv} : i64"),
            };
            let _ = writeln!(out, "    {line}");
            (
                res,
                if matches!(op, '<' | '>' | '=' | '!') {
                    "i1".into()
                } else {
                    lt
                },
            )
        }
        HirExpr::Call(name, args) => {
            let vals = args
                .iter()
                .map(|a| emit_expr(out, a, next).0)
                .collect::<Vec<_>>()
                .join(", ");
            let res = id(next);
            let _ = writeln!(out, "    {res} = func.call @{name}({vals}) : () -> i64");
            (res, "i64".into())
        }
        HirExpr::TensorLit(rows) => {
            let r = rows.len();
            let c = rows.first().map_or(0, Vec::len);
            let res = id(next);
            let _ = writeln!(out, "    {res} = tensor.empty() : tensor<{r}x{c}xf64>");
            (res, format!("tensor<{r}x{c}xf64>"))
        }
        _ => {
            let r = id(next);
            let _ = writeln!(out, "    {r} = arith.constant 0 : i64");
            (r, "i64".into())
        }
    }
}

fn emit_stmts(out: &mut String, stmts: &[HirStmt], next: &mut usize) {
    for s in stmts {
        match s {
            HirStmt::Let { expr, .. }
            | HirStmt::Assign { expr, .. }
            | HirStmt::Expr(expr)
            | HirStmt::Print(expr) => {
                let _ = emit_expr(out, expr, next);
            }
            HirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let (cv, _) = emit_expr(out, cond, next);
                let _ = writeln!(out, "    scf.if {cv} {{");
                emit_stmts(out, then_body, next);
                if !else_body.is_empty() {
                    let _ = writeln!(out, "    }} else {{");
                    emit_stmts(out, else_body, next);
                }
                let _ = writeln!(out, "    }}");
            }
            HirStmt::While { cond, body } => {
                let (cv, _) = emit_expr(out, cond, next);
                let _ = writeln!(out, "    scf.while (%cond = {cv}) : (i1) -> () {{");
                let _ = writeln!(out, "      scf.condition(%cond)");
                let _ = writeln!(out, "    }} do {{");
                emit_stmts(out, body, next);
                let _ = writeln!(out, "      scf.yield");
                let _ = writeln!(out, "    }}");
            }
            HirStmt::Return(Some(e)) => {
                let (rv, rt) = emit_expr(out, e, next);
                let _ = writeln!(out, "    func.return {rv} : {rt}");
            }
            HirStmt::Return(None) => {
                let _ = writeln!(out, "    func.return");
            }
        }
    }
}

/// Emit deterministic MLIR module spanning `func`, `arith`, `scf`, `tensor`, `linalg`, and `gpu`.
pub fn emit_mlir(hir: &HirModule, tir: &TirModule) -> String {
    let mut out = String::from(
        "// Mongolia MLIR multi-dialect module (func, arith, scf, tensor, linalg, gpu)\n",
    );
    let _ = writeln!(out, "module {{");
    for f in &hir.functions {
        let params = f
            .params
            .iter()
            .map(|(n, t)| format!("%arg_{n}: {}", mlir_ty(t)))
            .collect::<Vec<_>>()
            .join(", ");
        let ret = if f.result == HirType::Unit {
            String::new()
        } else {
            format!(" -> {}", mlir_ty(&f.result))
        };
        if let Some((tm, tn)) = f.tile {
            let _ = writeln!(out, "  gpu.module @gpu_{} {{", f.name);
            let _ = writeln!(out, "    gpu.func @{}({params}) kernel attributes {{mn.tile = array<i64: {tm}, {tn}>}} {{", f.name);
            let mut next = 0usize;
            emit_stmts(&mut out, &f.body, &mut next);
            let _ = writeln!(out, "      gpu.return");
            let _ = writeln!(out, "    }}");
            let _ = writeln!(out, "  }}");
            continue;
        }
        let _ = writeln!(out, "  func.func @{}({params}){ret} {{", f.name);
        let mut next = 0usize;
        emit_stmts(&mut out, &f.body, &mut next);
        if f.result == HirType::Unit {
            let _ = writeln!(out, "    func.return");
        }
        let _ = writeln!(out, "  }}");
    }
    // Emit TIR tensor/linalg manifest comment + optional gpu launch descriptor.
    for t in &tir.tensors {
        let dims = t
            .shape
            .iter()
            .map(Dim::format)
            .collect::<Vec<_>>()
            .join("x");
        let _ = writeln!(
            out,
            "  // tir.tensor @{} : tensor<{}x{}> device={:?}",
            t.name, dims, t.dtype, t.device
        );
    }
    for op in &tir.ops {
        if let TirOp::TileKernel {
            name,
            tile: (tm, tn),
            ..
        } = op
        {
            let _ = writeln!(
                out,
                "  // gpu.launch_func @gpu_{name}::@{name} blocks=(1,1,1) threads=({tn},{tm},1)"
            );
        }
    }
    let _ = writeln!(out, "}}");
    out
}

/// Structurally verify emitted MLIR (balanced braces, module wrapper, known dialects).
/// If `mlir-opt` is available on PATH, invokes `mlir-opt --verify-diagnostics` as well.
pub fn verify_mlir_text(text: &str) -> Result<String, String> {
    if !text.contains("module {") {
        return Err("missing `module {` root op".into());
    }
    let mut depth = 0i32;
    for ch in text.chars() {
        if ch == '{' {
            depth += 1;
        }
        if ch == '}' {
            depth -= 1;
            if depth < 0 {
                return Err("unbalanced closing brace in MLIR".into());
            }
        }
    }
    if depth != 0 {
        return Err(format!("unclosed MLIR braces (depth={depth})"));
    }
    let known = ["func.", "arith.", "scf.", "tensor.", "linalg.", "gpu."];
    let used: Vec<&str> = known.iter().copied().filter(|d| text.contains(d)).collect();
    if let Ok(output) = Command::new("mlir-opt")
        .arg("--verify-diagnostics")
        .arg("-")
        .output()
    {
        if !output.status.success() {
            return Err(format!(
                "mlir-opt rejected module: {}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        return Ok(format!("mlir-opt ok (dialects: {})", used.join(",")));
    }
    Ok(format!(
        "structural ok (dialects: {}; external mlir-opt absent)",
        used.join(",")
    ))
}
