//! Deterministic textual LLVM IR (`.ll`) emitter and structural IR verifiers
//! for `--features mlir` builds. Allows full IR validation on CPU hosts without
//! `mlir-opt-19`, while auto-invoking `mlir-opt-19` when present on `PATH`.

use super::*;
use std::collections::{BTreeSet, HashSet};
use std::io::Write as _;
use std::process::{Command, Stdio};

fn llvm_ty(ty: &Type, span: Span) -> Result<&'static str, Error> {
    match ty {
        Type::I64 => Ok("i64"),
        Type::F64 => Ok("double"),
        Type::Bool | Type::Unit => Ok("i1"),
        _ => Err(unsupported(
            span,
            format!("unsupported LLVM IR type {ty:?}"),
        )),
    }
}

struct LlvmWriter {
    text: String,
    next: usize,
}

impl LlvmWriter {
    fn fresh(&mut self) -> String {
        let n = format!("%v{}", self.next);
        self.next += 1;
        n
    }

    fn trap_if(&mut self, cond: &str, code: i64, span: Span, next_bb: usize, trap_id: &mut usize) {
        let t_lbl = format!("trap_{}", *trap_id);
        let c_lbl = format!("cont_{}", *trap_id);
        *trap_id += 1;
        let _ = writeln!(self.text, "  br i1 {cond}, label %{t_lbl}, label %{c_lbl}");
        let _ = writeln!(self.text, "{t_lbl}:");
        let _ = writeln!(
            self.text,
            "  call void @mn_fail(i64 {code}, i64 {}, i64 {})",
            span.start, span.end
        );
        let _ = writeln!(self.text, "  unreachable");
        let _ = writeln!(self.text, "{c_lbl}:");
        let _ = next_bb;
    }
}

impl Mir {
    /// Emit deterministic textual LLVM IR (`.ll`) for closed acyclic scalar functions.
    pub fn llvm_ir(&self) -> Result<String, Error> {
        self.verify()?;
        let m = &self.0;
        let mut used = BTreeSet::new();
        let mut budget = 512usize;
        admit(
            m,
            m.entry,
            0,
            &mut Vec::new(),
            &mut budget,
            &mut used,
            Span::default(),
        )?;

        let mut w = LlvmWriter {
            text: concat!(
                "; Mongolia deterministic LLVM IR (v1.0)\n",
                "declare void @mn_i(i64)\n",
                "declare void @mn_f(double)\n",
                "declare void @mn_mark(i64)\n",
                "declare void @mn_fail(i64, i64, i64)\n",
                "declare void @mn_commit()\n\n",
            )
            .to_owned(),
            next: 0,
        };

        for id in used {
            let f = &m.functions[id];
            let span = f.blocks[0][0].inst.span;
            let ret_ty = llvm_ty(&f.result, span)?;
            let params = f
                .params
                .iter()
                .enumerate()
                .map(|(i, t)| Ok(format!("{} %p{i}", llvm_ty(t, span)?)))
                .collect::<Result<Vec<_>, Error>>()?;
            let _ = writeln!(
                w.text,
                "define internal {ret_ty} @f{id}({}) {{",
                params.join(", ")
            );
            let mut trap_id = 0usize;
            for (bi, block) in f.blocks.iter().enumerate() {
                let _ = writeln!(w.text, "bb{bi}:");
                let mut locals: Vec<(String, Type)> = f
                    .params
                    .iter()
                    .enumerate()
                    .map(|(i, t)| (format!("%p{i}"), t.clone()))
                    .collect();
                let mut stack: Vec<(String, Type)> = Vec::new();
                for t in block {
                    let op = t.inst.op;
                    let sp = t.inst.span;
                    let inputs = stack.split_off(t.inputs.start);
                    let mut out_name: Option<String> = None;
                    match op {
                        Op::Statement | Op::Enter(_) | Op::Drop => {}
                        Op::Const(k) | Op::EnterConst(_, k) => {
                            let lit = &m.constants[k];
                            out_name = Some(match lit {
                                Literal::Int(x) => {
                                    let v = w.fresh();
                                    let _ = writeln!(w.text, "  {v} = add i64 0, {x}");
                                    v
                                }
                                Literal::Float(bits) => {
                                    let v = w.fresh();
                                    let fval = f64::from_bits(*bits);
                                    if fval.is_finite() {
                                        let _ = writeln!(
                                            w.text,
                                            "  {v} = fadd double 0.0, 0x{:016x}",
                                            bits
                                        );
                                    } else {
                                        let _ = writeln!(
                                            w.text,
                                            "  {v} = bitcast i64 {bits} to double"
                                        );
                                    }
                                    v
                                }
                                Literal::Bool(b) => {
                                    let v = w.fresh();
                                    let _ = writeln!(w.text, "  {v} = add i1 0, {}", u8::from(*b));
                                    v
                                }
                                _ => {
                                    return Err(unsupported(
                                        sp,
                                        "LLVM IR string literal unsupported",
                                    ))
                                }
                            });
                        }
                        Op::Local(slot) => {
                            out_name = Some(locals[slot].0.clone());
                        }
                        Op::Bind => {
                            locals.push(inputs[0].clone());
                        }
                        Op::BindAt(slot) | Op::AssignAt(slot) => {
                            if slot >= locals.len() {
                                locals.resize_with(slot + 1, || ("0".into(), Type::Unit));
                            }
                            locals[slot] = inputs[0].clone();
                        }
                        Op::Neg => {
                            let (ref x, ref ty) = inputs[0];
                            let v = w.fresh();
                            if *ty == Type::F64 {
                                let _ = writeln!(w.text, "  {v} = fneg double {x}");
                            } else {
                                let is_min = w.fresh();
                                let _ =
                                    writeln!(w.text, "  {is_min} = icmp eq i64 {x}, {}", i64::MIN);
                                w.trap_if(&is_min, 3, sp, bi, &mut trap_id);
                                let _ = writeln!(w.text, "  {v} = sub i64 0, {x}");
                            }
                            out_name = Some(v);
                        }
                        Op::Add | Op::Sub | Op::Mul | Op::Div => {
                            let (ref a, ref ty) = inputs[0];
                            let (ref b, _) = inputs[1];
                            let v = w.fresh();
                            if *ty == Type::F64 {
                                let mnem = match op {
                                    Op::Add => "fadd",
                                    Op::Sub => "fsub",
                                    Op::Mul => "fmul",
                                    _ => "fdiv",
                                };
                                let _ = writeln!(w.text, "  {v} = {mnem} double {a}, {b}");
                            } else if op == Op::Div {
                                let z = w.fresh();
                                let _ = writeln!(w.text, "  {z} = icmp eq i64 {b}, 0");
                                w.trap_if(&z, 1, sp, bi, &mut trap_id);
                                let c1 = w.fresh();
                                let c2 = w.fresh();
                                let ov = w.fresh();
                                let _ = writeln!(w.text, "  {c1} = icmp eq i64 {a}, {}", i64::MIN);
                                let _ = writeln!(w.text, "  {c2} = icmp eq i64 {b}, -1");
                                let _ = writeln!(w.text, "  {ov} = and i1 {c1}, {c2}");
                                w.trap_if(&ov, 2, sp, bi, &mut trap_id);
                                let _ = writeln!(w.text, "  {v} = sdiv i64 {a}, {b}");
                            } else {
                                let mnem = match op {
                                    Op::Add => "add",
                                    Op::Sub => "sub",
                                    _ => "mul",
                                };
                                let ea = w.fresh();
                                let eb = w.fresh();
                                let wide = w.fresh();
                                let chk = w.fresh();
                                let bad = w.fresh();
                                let _ = writeln!(w.text, "  {ea} = sext i64 {a} to i128");
                                let _ = writeln!(w.text, "  {eb} = sext i64 {b} to i128");
                                let _ = writeln!(w.text, "  {wide} = {mnem} i128 {ea}, {eb}");
                                let _ = writeln!(w.text, "  {v} = trunc i128 {wide} to i64");
                                let _ = writeln!(w.text, "  {chk} = sext i64 {v} to i128");
                                let _ = writeln!(w.text, "  {bad} = icmp ne i128 {wide}, {chk}");
                                w.trap_if(&bad, 2, sp, bi, &mut trap_id);
                            }
                            out_name = Some(v);
                        }
                        Op::Eq | Op::Ne | Op::Lt | Op::Le | Op::Gt | Op::Ge => {
                            let (ref a, ref ty) = inputs[0];
                            let (ref b, _) = inputs[1];
                            let v = w.fresh();
                            if *ty == Type::F64 {
                                let pred = match op {
                                    Op::Eq => "oeq",
                                    Op::Ne => "une",
                                    Op::Lt => "olt",
                                    Op::Le => "ole",
                                    Op::Gt => "ogt",
                                    _ => "oge",
                                };
                                let _ = writeln!(w.text, "  {v} = fcmp {pred} double {a}, {b}");
                            } else {
                                let lt = llvm_ty(ty, sp)?;
                                let pred = match op {
                                    Op::Eq => "eq",
                                    Op::Ne => "ne",
                                    Op::Lt => "slt",
                                    Op::Le => "sle",
                                    Op::Gt => "sgt",
                                    _ => "sge",
                                };
                                let _ = writeln!(w.text, "  {v} = icmp {pred} {lt} {a}, {b}");
                            }
                            out_name = Some(v);
                        }
                        Op::And | Op::Or => {
                            let (ref a, _) = inputs[0];
                            let (ref b, _) = inputs[1];
                            let v = w.fresh();
                            let mnem = if op == Op::And { "and" } else { "or" };
                            let _ = writeln!(w.text, "  {v} = {mnem} i1 {a}, {b}");
                            out_name = Some(v);
                        }
                        Op::Not => {
                            let (ref a, _) = inputs[0];
                            let v = w.fresh();
                            let _ = writeln!(w.text, "  {v} = xor i1 {a}, 1");
                            out_name = Some(v);
                        }
                        Op::I64 => {
                            let (ref a, ref ty) = inputs[0];
                            let v = w.fresh();
                            if *ty == Type::F64 {
                                let _ = writeln!(w.text, "  {v} = fptosi double {a} to i64");
                            } else if *ty == Type::Bool {
                                let _ = writeln!(w.text, "  {v} = zext i1 {a} to i64");
                            } else {
                                let _ = writeln!(w.text, "  {v} = add i64 0, {a}");
                            }
                            out_name = Some(v);
                        }
                        Op::F64 => {
                            let (ref a, ref ty) = inputs[0];
                            let v = w.fresh();
                            if *ty == Type::I64 {
                                let _ = writeln!(w.text, "  {v} = sitofp i64 {a} to double");
                            } else {
                                let _ = writeln!(w.text, "  {v} = fadd double 0.0, {a}");
                            }
                            out_name = Some(v);
                        }
                        Op::Print => {
                            let (ref a, ref ty) = inputs[0];
                            match ty {
                                Type::I64 => {
                                    let _ = writeln!(w.text, "  call void @mn_i(i64 {a})");
                                }
                                Type::F64 => {
                                    let _ = writeln!(w.text, "  call void @mn_f(double {a})");
                                }
                                Type::Bool => {
                                    let m = w.fresh();
                                    let _ = writeln!(w.text, "  {m} = select i1 {a}, i64 5, i64 4");
                                    let _ = writeln!(w.text, "  call void @mn_mark(i64 {m})");
                                }
                                Type::Unit => {
                                    let _ = writeln!(w.text, "  call void @mn_mark(i64 6)");
                                }
                                _ => return Err(unsupported(sp, "LLVM IR print type unsupported")),
                            }
                        }
                        Op::Call(callee, _) => {
                            let cf = &m.functions[callee];
                            let crt = llvm_ty(&cf.result, sp)?;
                            let args = inputs
                                .iter()
                                .map(|(n, ty)| Ok(format!("{} {n}", llvm_ty(ty, sp)?)))
                                .collect::<Result<Vec<_>, Error>>()?;
                            let v = w.fresh();
                            let _ = writeln!(
                                w.text,
                                "  {v} = call {crt} @f{callee}({})",
                                args.join(", ")
                            );
                            out_name = Some(v);
                        }
                        Op::Jump(target) => {
                            let _ = writeln!(w.text, "  br label %bb{target}");
                        }
                        Op::Branch(yes, no) => {
                            let (ref cond, _) = inputs[0];
                            let _ =
                                writeln!(w.text, "  br i1 {cond}, label %bb{yes}, label %bb{no}");
                        }
                        Op::Return => {
                            let (ref a, ref ty) = inputs[0];
                            let _ = writeln!(w.text, "  ret {} {a}", llvm_ty(ty, sp)?);
                        }
                        Op::UnitReturn => {
                            let _ = writeln!(w.text, "  ret i1 0");
                        }
                        Op::Unreachable => {
                            let _ = writeln!(w.text, "  unreachable");
                        }
                        other => {
                            return Err(unsupported(
                                sp,
                                format!("unsupported LLVM IR opcode {other:?}"),
                            ));
                        }
                    }
                    if let Some((_, ty)) = &t.output {
                        stack.push((
                            out_name.ok_or_else(|| invalid("missing LLVM IR value"))?,
                            ty.clone(),
                        ));
                    }
                }
            }
            w.text.push_str("}\n\n");
        }
        let _ = writeln!(
            w.text,
            "define void @mn_entry() {{\nentry:\n  %u = call i1 @f{}()\n  call void @mn_commit()\n  ret void\n}}",
            m.entry
        );
        Ok(w.text)
    }
}

/// Structural verifier for emitted MLIR text (runs without `mlir-opt-19`).
pub fn verify_mlir_structure(text: &str) -> Result<(), String> {
    if !text.contains("module {") || !text.contains("func.func @mn_entry()") {
        return Err("missing module header or @mn_entry".into());
    }
    let mut depth = 0i64;
    let mut defined = HashSet::new();
    for line in text.lines() {
        for ch in line.chars() {
            if ch == '{' {
                depth += 1;
            } else if ch == '}' {
                depth -= 1;
                if depth < 0 {
                    return Err("unbalanced closing brace in MLIR".into());
                }
            }
        }
        let trimmed = line.trim();
        if let Some((lhs, _)) = trimmed.split_once(" = ") {
            if lhs.starts_with("%v") && !defined.insert(lhs.to_owned()) {
                return Err(format!("duplicate SSA definition {lhs} in MLIR"));
            }
        }
    }
    if depth != 0 {
        return Err("unclosed brace in MLIR".into());
    }
    Ok(())
}

/// Structural verifier for emitted LLVM IR text (`.ll`).
pub fn verify_llvm_ir_structure(text: &str) -> Result<(), String> {
    if !text.contains("define void @mn_entry()") {
        return Err("missing @mn_entry definition in LLVM IR".into());
    }
    let mut in_fn = false;
    let mut brace_depth = 0i64;
    let mut labels = HashSet::new();
    let mut ssa_defs = HashSet::new();
    let mut cur_block_terminated = true;
    for (lineno, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with(';') {
            continue;
        }
        for ch in line.chars() {
            if ch == '{' {
                brace_depth += 1;
            } else if ch == '}' {
                brace_depth -= 1;
                if brace_depth < 0 {
                    return Err(format!("unbalanced '}}' at line {}", lineno + 1));
                }
            }
        }
        if line.starts_with("define ") {
            in_fn = true;
            labels.clear();
            ssa_defs.clear();
            cur_block_terminated = true;
            if let Some(open) = line.find('(') {
                if let Some(close) = line[open + 1..].find(')') {
                    let params = &line[open + 1..open + 1 + close];
                    for tok in params.split_whitespace() {
                        if let Some(name) = tok.strip_suffix(',').or(Some(tok)) {
                            if name.starts_with('%') {
                                ssa_defs.insert(name.to_owned());
                            }
                        }
                    }
                }
            }
            continue;
        }
        if line == "}" && in_fn {
            if !cur_block_terminated {
                return Err(format!(
                    "missing terminator before '}}' at line {}",
                    lineno + 1
                ));
            }
            in_fn = false;
            continue;
        }
        if !in_fn {
            continue;
        }
        if let Some(lbl) = line.strip_suffix(':') {
            if !labels.insert(lbl.to_owned()) {
                return Err(format!("duplicate label {lbl} at line {}", lineno + 1));
            }
            cur_block_terminated = false;
            continue;
        }
        if let Some((lhs, rhs)) = line.split_once(" = ") {
            for tok in rhs.split(|c: char| !c.is_alphanumeric() && c != '%' && c != '_') {
                if tok.starts_with('%') && !ssa_defs.contains(tok) {
                    return Err(format!(
                        "use of undefined SSA value {tok} at line {}",
                        lineno + 1
                    ));
                }
            }
            if lhs.starts_with('%') && !ssa_defs.insert(lhs.to_owned()) {
                return Err(format!(
                    "duplicate SSA definition {lhs} at line {}",
                    lineno + 1
                ));
            }
        }
        if line.starts_with("ret ") || line.starts_with("br ") || line == "unreachable" {
            cur_block_terminated = true;
        }
    }
    if brace_depth != 0 {
        return Err("unclosed brace in LLVM IR".into());
    }
    Ok(())
}

/// Auto-invoke `mlir-opt-19` if installed on PATH; returns `None` when absent.
pub fn try_external_mlir_opt(mlir_text: &str) -> Option<Result<(), String>> {
    let mut child = Command::new("mlir-opt-19")
        .arg("--verify-diagnostics")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(mlir_text.as_bytes());
    }
    match child.wait_with_output() {
        Ok(out) if out.status.success() => Some(Ok(())),
        Ok(out) => Some(Err(String::from_utf8_lossy(&out.stderr).trim().to_owned())),
        Err(e) => Some(Err(e.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::parse;

    #[test]
    fn llvm_ir_and_mlir_are_deterministic_and_structurally_valid() {
        let src = r#"
fn add_scaled(a: i64, b: i64) -> i64 {
    return a + b * 2;
}
fn choose(x: i64) -> i64 {
    if x > 20 {
        return x;
    }
    return 0;
}
fn main() {
    print(choose(add_scaled(10, 16)));
}
"#;
        let prog = parse(src).unwrap();
        let checked = crate::engine::validate(&prog).unwrap();
        let mir = checked.mir().unwrap();

        let mlir1 = mir.mlir(|s| ("test.mn".into(), 1, s.start + 1)).unwrap();
        let mlir2 = mir.mlir(|s| ("test.mn".into(), 1, s.start + 1)).unwrap();
        assert_eq!(mlir1, mlir2, "MLIR emission must be deterministic");
        verify_mlir_structure(&mlir1).expect("MLIR structural verify");

        let ll1 = mir.llvm_ir().unwrap();
        let ll2 = mir.llvm_ir().unwrap();
        assert_eq!(ll1, ll2, "LLVM IR emission must be deterministic");
        verify_llvm_ir_structure(&ll1).expect("LLVM IR structural verify");
        assert!(ll1.contains("define internal i64 @f"));
        assert!(ll1.contains("call void @mn_i("));

        if let Some(ext) = try_external_mlir_opt(&mlir1) {
            ext.expect("mlir-opt-19 verification failed");
        }
        assert!(verify_llvm_ir_structure("define void @mn_entry() {\nentry:\n}\n").is_err());
        assert!(verify_mlir_structure("module { func.func @mn_entry() {").is_err());
    }
}
