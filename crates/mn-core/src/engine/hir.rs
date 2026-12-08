//! Typed, resolved expression sequences. No backend instruction encoding.
use super::{area, checker, error};
use crate::frontend::{Error, Span, Type};
use std::fmt::Write;

<<<<<<< Updated upstream
=======
<<<<<<< HEAD
pub(super) struct Module {
    pub entry: usize,
    pub functions: Vec<Body>,
}
pub(super) struct Body {
    pub params: Vec<Type>,
    pub result: Type,
    pub span: Span,
    pub statements: Vec<Statement>,
}
pub(super) struct Statement {
    pub end: End,
    pub ops: Vec<Node>,
}
#[derive(Debug)]
pub(super) enum End {
    Each(usize),
    Bind(usize, Option<Type>),
    TryBind(usize, Option<Type>),
=======
>>>>>>> Stashed changes
pub(super) struct Module<'a> {
    pub entry: usize,
    pub functions: Vec<Body<'a>>,
}
pub(super) struct Body<'a> {
    pub params: Vec<Type>,
    pub result: Type,
    pub span: Span,
    pub statements: Vec<Statement<'a>>,
}
pub(super) struct Statement<'a> {
    pub end: End,
    pub ops: Vec<Node<'a>>,
}
#[derive(Debug)]
pub(super) enum End {
    Bind(usize, Option<Type>),
<<<<<<< Updated upstream
=======
>>>>>>> 5eef5308bfb3846067873443bfd2537afb9974fe
>>>>>>> Stashed changes
    Print,
    Return(bool),
    Discard,
}
<<<<<<< Updated upstream
pub(super) struct Node<'a> {
    pub op: Op<'a>,
=======
<<<<<<< HEAD
pub(super) struct Node {
    pub op: Op,
=======
pub(super) struct Node<'a> {
    pub op: Op<'a>,
>>>>>>> 5eef5308bfb3846067873443bfd2537afb9974fe
>>>>>>> Stashed changes
    pub ty: Type,
    pub span: Span,
}
#[derive(Debug)]
<<<<<<< Updated upstream
=======
<<<<<<< HEAD
pub(super) enum Op {
    Int(i64),
    Float(u64),
    Bool(bool),
    Str(String),
=======
>>>>>>> Stashed changes
pub(super) enum Op<'a> {
    Int(i64),
    Float(u64),
    Bool(bool),
    Str(&'a str),
<<<<<<< Updated upstream
=======
>>>>>>> 5eef5308bfb3846067873443bfd2537afb9974fe
>>>>>>> Stashed changes
    Read(usize),
    Call(usize),
    Cast(Type),
    Neg,
    Binary(char),
<<<<<<< Updated upstream
=======
<<<<<<< HEAD
    Case(usize, usize),
    Data(crate::frontend::DataOp, crate::frontend::DataType),
    Builtin(crate::frontend::Builtin, usize),
=======
>>>>>>> 5eef5308bfb3846067873443bfd2537afb9974fe
>>>>>>> Stashed changes
    Tensor(usize, usize),
}

fn invalid(span: Span) -> Error {
    error(&span, "E_HIR", "invalid typed HIR")
}

<<<<<<< Updated upstream
impl Module<'_> {
=======
<<<<<<< HEAD
impl Module {
=======
impl Module<'_> {
>>>>>>> 5eef5308bfb3846067873443bfd2537afb9974fe
>>>>>>> Stashed changes
    pub fn verify(&self) -> Result<(), Error> {
        let main = self
            .functions
            .get(self.entry)
            .ok_or_else(|| invalid(Span::default()))?;
        if !main.params.is_empty() || main.result != Type::Unit {
            return Err(invalid(main.span));
        }
        for f in &self.functions {
            let bad = || invalid(f.span);
            if f.span.start > f.span.end {
                return Err(bad());
            }
            for ty in f.params.iter().chain([&f.result]) {
                checker::validate_type(ty, &f.span).map_err(|_| bad())?;
            }
            let mut slots = f.params.clone();
            let mut stack = Vec::new();
            let mut returned = false;
            for stmt in &f.statements {
                if returned {
                    return Err(bad());
                }
                for node in &stmt.ops {
                    if node.span.start < f.span.start
                        || node.span.end > f.span.end
                        || node.span.start > node.span.end
                    {
                        return Err(invalid(node.span));
                    }
                    node.verify(self, &slots, &mut stack)?;
                }
                match (&stmt.end, stack.as_slice()) {
<<<<<<< Updated upstream
=======
<<<<<<< HEAD
                    (End::Each(id), [Type::Array(_) | Type::VectorI64])
                        if self
                            .functions
                            .get(*id)
                            .is_some_and(|f| f.params == [Type::I64] && f.result == Type::Unit) => {
                    }
                    (End::TryBind(id, ann), [ty])
                        if *id == slots.len()
                            && ty == &f.result
                            && matches!(ty, Type::ResultI64 | Type::OptionI64)
                            && ann.as_ref().is_none_or(|a| *a == Type::I64) =>
                    {
                        slots.push(Type::I64)
                    }
=======
>>>>>>> 5eef5308bfb3846067873443bfd2537afb9974fe
>>>>>>> Stashed changes
                    (End::Bind(id, ann), [ty])
                        if *id == slots.len() && ann.as_ref().is_none_or(|t| t == ty) =>
                    {
                        slots.push(ty.clone())
                    }
                    (End::Print | End::Discard, [_]) => {}
                    (End::Return(true), [ty]) if ty == &f.result => returned = true,
                    (End::Return(false), []) if f.result == Type::Unit => returned = true,
                    _ => return Err(bad()),
                }
                stack.clear();
            }
            if !returned && f.result != Type::Unit {
                return Err(bad());
            }
        }
        Ok(())
    }

    pub fn dump(&self) -> String {
        let mut out = format!("module entry f{}\n", self.entry);
        for (idx, f) in self.functions.iter().enumerate() {
            writeln!(out, "fn f{idx} {:?} -> {:?}", f.params, f.result).expect("String writer");
            for stmt in &f.statements {
                for node in &stmt.ops {
                    write!(out, "  ").expect("String writer");
                    match &node.op {
                        Op::Int(v) => write!(out, "int {v}"),
                        Op::Float(v) => write!(out, "f64bits {v:016x}"),
                        Op::Bool(v) => write!(out, "bool {v}"),
                        Op::Str(v) => write!(out, "str {v:?}"),
                        op => write!(out, "{op:?}"),
                    }
                    .expect("String writer");
                    writeln!(out, " : {:?}", node.ty).expect("String writer");
                }
                match stmt.end {
                    End::Bind(slot, _) => writeln!(out, "  bind {slot}"),
                    ref end => writeln!(out, "  {end:?}"),
                }
                .expect("String writer");
            }
        }
        out
    }
}

<<<<<<< Updated upstream
=======
<<<<<<< HEAD
impl Node {
    fn verify(&self, module: &Module, slots: &[Type], stack: &mut Vec<Type>) -> Result<(), Error> {
=======
>>>>>>> Stashed changes
impl Node<'_> {
    fn verify(
        &self,
        module: &Module<'_>,
        slots: &[Type],
        stack: &mut Vec<Type>,
    ) -> Result<(), Error> {
<<<<<<< Updated upstream
=======
>>>>>>> 5eef5308bfb3846067873443bfd2537afb9974fe
>>>>>>> Stashed changes
        let bad = || invalid(self.span);
        let actual = match &self.op {
            Op::Int(_) => Type::I64,
            Op::Float(bits) if f64::from_bits(*bits).is_finite() => Type::F64,
            Op::Bool(_) => Type::Bool,
            Op::Str(_) => Type::String,
            Op::Read(slot) => slots.get(*slot).ok_or_else(bad)?.clone(),
            Op::Neg => {
                let ty = stack.pop().ok_or_else(bad)?;
                if !matches!(ty, Type::I64 | Type::F64) {
                    return Err(bad());
                }
                ty
            }
            Op::Cast(to) => {
                if !matches!(stack.pop(), Some(Type::I64 | Type::F64))
                    || !matches!(to, Type::I64 | Type::F64)
                {
                    return Err(bad());
                }
                to.clone()
            }
            Op::Binary(op) => {
                let right = stack.pop().ok_or_else(bad)?;
                let left = stack.pop().ok_or_else(bad)?;
                checker::binary_type(*op, &left, &right, &self.span).map_err(|_| bad())?
            }
<<<<<<< Updated upstream
=======
<<<<<<< HEAD
            Op::Case(a, b) => {
                let Some(Type::Data(layout)) = stack.pop() else {
                    return Err(bad());
                };
                let l = module.functions.get(*a).ok_or_else(bad)?;
                let r = module.functions.get(*b).ok_or_else(bad)?;
                if !layout.sum
                    || l.params != [layout.scalar.ty()]
                    || r.params != l.params
                    || r.result != l.result
                {
                    return Err(bad());
                }
                l.result.clone()
            }
            Op::Data(op, t) => op
                .result(*t, &stack.pop().ok_or_else(bad)?, self.span)
                .map_err(|_| bad())?,
            Op::Builtin(op, n) => {
                let i = stack.len().checked_sub(*n).ok_or_else(bad)?;
                let ty = op.result(&stack[i..], self.span).map_err(|_| bad())?;
                stack.truncate(i);
                ty
            }
=======
>>>>>>> 5eef5308bfb3846067873443bfd2537afb9974fe
>>>>>>> Stashed changes
            Op::Tensor(r, c) => {
                let count = area(*r, *c, &self.span).map_err(|_| bad())?;
                let start = stack.len().checked_sub(count).ok_or_else(bad)?;
                if stack[start..].iter().any(|t| *t != Type::F64) {
                    return Err(bad());
                }
                stack.truncate(start);
                Type::Tensor(*r, *c)
            }
            Op::Call(id) => {
                let callee = module.functions.get(*id).ok_or_else(bad)?;
                let start = stack
                    .len()
                    .checked_sub(callee.params.len())
                    .ok_or_else(bad)?;
                if stack[start..] != callee.params {
                    return Err(bad());
                }
                stack.truncate(start);
                callee.result.clone()
            }
            _ => return Err(bad()),
        };
        if actual != self.ty {
            return Err(bad());
        }
        stack.push(actual);
        Ok(())
    }
}
