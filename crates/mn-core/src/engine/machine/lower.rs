use super::*;
use std::collections::HashMap;
impl CheckedProgram<'_> {
    pub fn mir(&self) -> Result<Mir, Error> {
        self.hir.verify()?;
        let mut constants = Vec::new();
        let mut ids = HashMap::new();
        let mut literal = |k: Literal| {
            Op::Const(*ids.entry(k.clone()).or_insert_with(|| {
                let id = constants.len();
                constants.push(k);
                id
            }))
        };
        let mut functions = Vec::new();
        for f in &self.hir.functions {
            let mut body = Vec::new();
            let mut emit = |op, span| body.push(Inst { op, span });
            for stmt in &f.statements {
                emit(Op::Statement, f.span);
                // Restore preorder expression-entry fuel checks from verified postorder nodes.
                let n = stmt.ops.len();
                let mut opens = vec![Vec::new(); n];
                let mut starts = Vec::new();
                let mut depths = vec![0; n];
                let mut arities = Vec::new();
                use hir::Op as H;
                for (j, node) in stmt.ops.iter().enumerate() {
                    let arity = match node.op {
                        H::Builtin(_, n) => n,
                        H::Case(..) | H::Data(..) | H::Neg | H::Cast(_) => 1,
                        H::Binary(_) => 2,
                        H::Call(id) => self.hir.functions[id].params.len(),
                        H::Tensor(r, c) => area(r, c, &node.span)?,
                        _ => 0,
                    };
                    let base = starts
                        .len()
                        .checked_sub(arity)
                        .ok_or_else(|| invalid("invalid HIR arity"))?;
                    let first = starts.get(base).copied().unwrap_or(j);
                    starts.truncate(base);
                    starts.push(first);
                    opens[first].push(j);
                    arities.push(arity);
                }
                let mut pending = vec![0];
                for j in (0..n).rev() {
                    let d = pending.pop().ok_or_else(|| invalid("invalid HIR depth"))?;
                    depths[j] = d;
                    pending.extend(std::iter::repeat_n(d + 1, arities[j]));
                }
                for (j, node) in stmt.ops.iter().enumerate() {
                    for &k in opens[j].iter().rev() {
                        emit(Op::Enter(depths[k]), stmt.ops[k].span);
                    }
                    let op = match &node.op {
                        H::Case(a, b) => Op::Case(*a, *b, depths[j]),
                        H::Data(op, t) => Op::Data(*op as usize, t.word()),
                        H::Builtin(op, n) => Op::Builtin(*op as usize, *n),
                        H::Int(x) => literal(Literal::Int(*x)),
                        H::Float(x) => literal(Literal::Float(*x)),
                        H::Bool(x) => literal(Literal::Bool(*x)),
                        H::Str(x) => literal(Literal::Text((*x).into())),
                        H::Read(k) => Op::Local(*k),
                        H::Neg => Op::Neg,
                        H::Call(k) => Op::Call(*k, depths[j]),
                        H::Tensor(r, c) => Op::Tensor(*r, *c),
                        H::Cast(Type::F64) => Op::F64,
                        H::Cast(Type::I64) => Op::I64,
                        H::Binary('+') => Op::Add,
                        H::Binary('-') => Op::Sub,
                        H::Binary('*') => Op::Mul,
                        H::Binary('/') => Op::Div,
                        H::Binary('@') => Op::Matmul,
                        _ => return Err(invalid("unsupported HIR operation")),
                    };
                    emit(op, node.span);
                }
                emit(
                    match stmt.end {
                        hir::End::Each(id) => Op::Each(id),
                        hir::End::TryBind(..) => Op::TryBind,
                        hir::End::Bind(..) => Op::Bind,
                        hir::End::Discard => Op::Drop,
                        hir::End::Print => Op::Print,
                        hir::End::Return(true) => Op::Return,
                        hir::End::Return(false) => Op::UnitReturn,
                    },
                    stmt.ops.last().map_or(f.span, |n| n.span),
                );
            }
            if !body.last().is_some_and(|i| i.op.terminal()) {
                body.push(Inst {
                    op: Op::UnitReturn,
                    span: f.span,
                });
            }
            functions.push(Function {
                params: f.params.clone(),
                result: f.result.clone(),
                blocks: vec![body],
            });
        }
        Mir::from_ops(Module {
            constants,
            entry: self.hir.entry,
            functions,
        })
    }
}
impl Mir {
    pub(super) fn from_ops(m: Module<Inst>) -> Result<Self, Error> {
        let mut typed: Vec<_> = m
            .functions
            .iter()
            .map(|f| Function {
                params: f.params.clone(),
                result: f.result.clone(),
                blocks: f.blocks.iter().map(|_| Vec::new()).collect(),
            })
            .collect();
        verify(&m, |f, b, pc, inputs, ty| {
            let output = ty.map(|t| (inputs.start, t));
            typed[f].blocks[b].push(TypedInst {
                inst: m.functions[f].blocks[b][pc].clone(),
                inputs,
                output,
            });
        })?;
        Ok(Mir(Module {
            entry: m.entry,
            constants: m.constants,
            functions: typed,
        }))
    }
}
