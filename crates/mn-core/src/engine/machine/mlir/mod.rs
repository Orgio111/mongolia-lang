//! Textual MLIR for small closed, acyclic CPU programs.
use super::*;
use std::collections::BTreeSet;

pub mod llvm_ir;
mod ops;
use crate::frontend::Scalar;
pub use llvm_ir::{try_external_mlir_opt, verify_llvm_ir_structure, verify_mlir_structure};

fn unsupported(span: Span, detail: impl Into<String>) -> Error {
    error(&span, "E_MLIR", detail)
}

fn layout(ty: &Type, span: Span) -> Result<String, Error> {
    Ok(match ty {
        Type::I64 => "i64".into(),
        Type::F64 => "f64".into(),
        Type::Bool | Type::Unit => "i1".into(),
        Type::Data(d) if d.scalar == Scalar::Int => "vector<2xi64>".into(),
        Type::Tensor(r, c) if r.checked_mul(*c).is_some_and(|n| (1..=16).contains(&n)) => {
            format!("vector<{}xf64>", r * c)
        }
        _ => return Err(unsupported(span, format!("unsupported MLIR type {ty:?}"))),
    })
}

// Count both sides of every branch. Repeated calls consume the shared budget.
fn admit(
    m: &Module<TypedInst>,
    id: usize,
    depth: usize,
    path: &mut Vec<usize>,
    remaining: &mut usize,
    used: &mut BTreeSet<usize>,
    call: Span,
) -> Result<(), Error> {
    if depth >= MAX_DEPTH || path.contains(&id) {
        return Err(unsupported(call, "recursive or excessively deep MLIR call"));
    }
    path.push(id);
    used.insert(id);
    for (b, block) in m.functions[id].blocks.iter().enumerate() {
        for t in block {
            let Inst { op, span } = t.inst;
            *remaining = remaining.checked_sub(1).ok_or_else(|| {
                unsupported(span, "MLIR expanded instruction limit (512) exceeded")
            })?;
            match op {
                Op::Call(next, d) => admit(m, next, depth + 2 + d, path, remaining, used, span)?,
                Op::Spawn(..) => {
                    return Err(unsupported(span, "MLIR spawn concurrency is unsupported"))
                }
                Op::Case(a, z, d) => {
                    admit(m, a, depth + 2 + d, path, remaining, used, span)?;
                    admit(m, z, depth + 2 + d, path, remaining, used, span)?;
                }
                Op::Enter(d) if depth + 1 + d > MAX_DEPTH => {
                    return Err(unsupported(span, "MLIR expression depth limit"))
                }
                Op::Jump(n) if n <= b => return Err(unsupported(span, "MLIR backward edge")),
                Op::Branch(y, n) if y <= b || n <= b => {
                    return Err(unsupported(span, "MLIR backward edge"))
                }
                _ => {}
            }
        }
    }
    path.pop();
    Ok(())
}

#[derive(Clone)]
struct Val {
    name: String,
    ty: Type,
}
pub type TrapSites = BTreeSet<(i64, usize, usize)>;

struct Writer {
    native: bool,
    traps: TrapSites,
    text: String,
    next: usize,
    loc: String,
}

impl Writer {
    fn line(&mut self, op: impl std::fmt::Display) {
        writeln!(self.text, "    {op} {}", self.loc).expect("String writer");
    }
    fn val(&mut self, op: impl std::fmt::Display) -> String {
        let name = format!("%v{}", self.next);
        self.next += 1;
        self.line(format_args!("{name} = {op}"));
        name
    }
    fn integer(&mut self, x: i64) -> String {
        self.val(format_args!("arith.constant {x} : i64"))
    }
}

fn location((file, line, col): (String, usize, usize)) -> String {
    let mut escaped = String::new();
    for b in file.bytes() {
        if (32..127).contains(&b) && b != b'"' && b != b'\\' {
            escaped.push(char::from(b));
        } else {
            write!(escaped, "\\{b:02X}").expect("String writer");
        }
    }
    format!("loc(\"{escaped}\":{line}:{col})")
}

impl Mir {
    /// Emit a module with MLIR file locations. The callback supplies file, one-based line and column.
    /// Callers that consume the text must run the pinned external verifier.
    pub fn mlir(
        &self,
        locate: impl FnMut(Span) -> (String, usize, usize),
    ) -> Result<String, Error> {
        self.mlir_with_traps(locate, false)
            .map(|(module, _)| module)
    }

    /// Return the compiler-generated trap sites alongside the module for AOT diagnostics.
    pub fn mlir_with_traps(
        &self,
        mut locate: impl FnMut(Span) -> (String, usize, usize),
        native: bool,
    ) -> Result<(String, TrapSites), Error> {
        self.verify()?;
        let m = &self.0;
        let mut used = BTreeSet::new();
        let mut budget = 512;
        admit(
            m,
            m.entry,
            0,
            &mut Vec::new(),
            &mut budget,
            &mut used,
            Span::default(),
        )?;
        let declarations = concat!(
            "module {\n",
            "  func.func private @mn_i(i64)\n",
            "  func.func private @mn_f(f64)\n",
            "  func.func private @mn_mark(i64)\n",
            "  func.func private @mn_fail(i64, i64, i64)\n",
        );
        let mut w = Writer {
            native,
            text: declarations.into(),
            traps: TrapSites::new(),
            next: 0,
            loc: String::new(),
        };
        let linkage = if native {
            " attributes {llvm.linkage = #llvm.linkage<internal>}"
        } else {
            ""
        };
        if native {
            w.text.push_str("  func.func private @mn_matmul_v1(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64)\n");
        }
        if !native {
            w.text.push_str("  func.func private @mn_commit()\n");
        }
        for id in used {
            let f = &m.functions[id];
            let span = f.blocks[0][0].inst.span;
            let args = f
                .params
                .iter()
                .enumerate()
                .map(|(i, t)| Ok(format!("%p{i}: {}", layout(t, span)?)))
                .collect::<Result<Vec<_>, Error>>()?;
            writeln!(
                w.text,
                "  func.func private @f{id}({}) -> {}{linkage} {{",
                args.join(", "),
                layout(&f.result, span)?
            )
            .expect("String writer");
            for (bi, block) in f.blocks.iter().enumerate() {
                if bi != 0 {
                    writeln!(w.text, "  ^bb{bi}:").expect("String writer");
                }
                let mut locals: Vec<_> = f
                    .params
                    .iter()
                    .enumerate()
                    .map(|(i, t)| Val {
                        name: format!("%p{i}"),
                        ty: t.clone(),
                    })
                    .collect();
                let mut stack = Vec::new();
                for t in block {
                    w.loc = location(locate(t.inst.span));
                    let inputs = stack.split_off(t.inputs.start);
                    let result = w.operation(m, t, &inputs, &mut locals)?;
                    if let Some((_, ty)) = &t.output {
                        stack.push(Val {
                            name: result.ok_or_else(|| invalid("missing MLIR result"))?,
                            ty: ty.clone(),
                        });
                    }
                    if w.text.len() > 4 * 1024 * 1024 {
                        return Err(unsupported(t.inst.span, "MLIR text exceeds 4 MiB"));
                    }
                }
            }
            if native {
                writeln!(w.text, "  }} {}", location(locate(span))).expect("String writer");
            } else {
                w.text.push_str("  }\n");
            }
        }
        let commit = if native {
            ""
        } else {
            "    func.call @mn_commit() : () -> ()\n"
        };
        writeln!(w.text,"  func.func @mn_entry() {{\n    %unit = func.call @f{}() : () -> i1\n{commit}    return\n  }}\n}}",m.entry).expect("String writer");
        Ok((w.text, w.traps))
    }
}
