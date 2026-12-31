//! Analysis for future differentiation. Identifiers describe primal operations only.
use super::{
    hir::{End, Op},
    CheckedProgram,
};
use crate::frontend::{Builtin, Type};
use std::collections::VecDeque;
#[derive(Debug, PartialEq, Eq)]
pub struct FunctionEffects {
    pub may_print: bool,
    pub real_result: bool,
    pub numerical_ops: Vec<&'static str>,
}
impl CheckedProgram<'_> {
    /// Mark transitive output effects, including both possible enum handlers and recursive calls.
    pub fn function_effects(&self) -> Vec<FunctionEffects> {
        let module = &self.hir;
        let mut callers = vec![Vec::new(); module.functions.len()];
        let mut queue = VecDeque::new();
        let mut summaries = Vec::new();
        for (id, f) in module.functions.iter().enumerate() {
            let mut may_print = false;
            let mut numerical_ops = Vec::new();
            walk_stmts(
                &f.statements,
                id,
                &mut callers,
                &mut may_print,
                &mut numerical_ops,
            );
            if may_print {
                queue.push_back(id);
            }
            summaries.push(FunctionEffects {
                may_print,
                real_result: matches!(f.result, Type::F64 | Type::Tensor(..)),
                numerical_ops,
            });
        }
        while let Some(child) = queue.pop_front() {
            for &parent in &callers[child] {
                if !summaries[parent].may_print {
                    summaries[parent].may_print = true;
                    queue.push_back(parent);
                }
            }
        }
        summaries
    }
}

fn walk_stmts(
    stmts: &[super::hir::Statement],
    id: usize,
    callers: &mut [Vec<usize>],
    may_print: &mut bool,
    numerical_ops: &mut Vec<&'static str>,
) {
    for s in stmts {
        match &s.end {
            End::Print => *may_print = true,
            End::Each(callee) => callers[*callee].push(id),
            End::If {
                then_block,
                else_block,
            } => {
                walk_stmts(
                    &then_block.statements,
                    id,
                    callers,
                    may_print,
                    numerical_ops,
                );
                if let Some(eb) = else_block {
                    walk_stmts(&eb.statements, id, callers, may_print, numerical_ops);
                }
            }
            End::For { block, .. } | End::While { block } | End::Spawn { block } => {
                walk_stmts(&block.statements, id, callers, may_print, numerical_ops);
            }
            _ => {}
        }
        for node in &s.ops {
            let rule = match &node.op {
                Op::Call(child) => {
                    callers[*child].push(id);
                    None
                }
                Op::Case(left, right) => {
                    callers[*left].push(id);
                    callers[*right].push(id);
                    None
                }
                Op::Binary(c) if matches!(node.ty, Type::F64 | Type::Tensor(..)) => match c {
                    '+' => Some("real.add"),
                    '-' => Some("real.sub"),
                    '*' => Some("real.mul"),
                    '/' => Some("real.div"),
                    '@' => Some("tensor.matmul"),
                    _ => None,
                },
                Op::Neg if node.ty == Type::F64 => Some("real.neg"),
                Op::Builtin(Builtin::Sum, _) => Some("tensor.sum"),
                Op::Builtin(Builtin::Transpose, _) => Some("tensor.transpose"),
                _ => None,
            };
            if let Some(op) = rule {
                numerical_ops.push(op);
            }
        }
    }
}
