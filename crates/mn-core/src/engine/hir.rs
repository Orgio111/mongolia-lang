//! Typed, resolved expression sequences. No backend instruction encoding.
use super::{area, checker, error};
use crate::frontend::{Error, Span, Type};
use std::fmt::Write;

pub(super) struct Module {
    pub entry: usize,
    pub functions: Vec<Body>,
}
pub(super) struct Body {
    pub params: Vec<Type>,
    pub result: Type,
    pub span: Span,
    pub statements: Vec<Statement>,
    pub is_extern_decl: bool,
    pub ad_attr: Option<crate::frontend::AdAttr>,
}
#[derive(Debug)]
pub(super) struct Block {
    pub statements: Vec<Statement>,
    pub span: Span,
}
#[derive(Debug)]
pub(super) struct Statement {
    pub end: End,
    pub ops: Vec<Node>,
}
#[derive(Debug)]
pub(super) enum End {
    Each(usize),
    Bind(usize, Option<Type>),
    AssignTo(usize),
    TryBind(usize, Option<Type>),
    If {
        then_block: Box<Block>,
        else_block: Option<Box<Block>>,
    },
    For {
        binder: usize,
        block: Box<Block>,
    },
    While {
        block: Box<Block>,
    },
    Spawn {
        block: Box<Block>,
    },
    Break,
    Continue,
    Print,
    Return(bool),
    Discard,
}
#[derive(Debug)]
pub(super) struct Node {
    pub op: Op,
    pub ty: Type,
    pub span: Span,
}
#[derive(Debug)]
pub(super) enum Op {
    Int(i64),
    Float(u64),
    Bool(bool),
    Str(String),
    Take(usize),
    Read(usize),
    Call(usize),
    Cast(Type),
    Neg,
    Not,
    Binary(char),
    Case(usize, usize),
    Data(crate::frontend::DataOp, crate::frontend::DataType, usize),
    Builtin(crate::frontend::Builtin, usize),
    Tensor(usize, usize),
}

fn invalid(span: Span) -> Error {
    error(&span, "E_HIR", "invalid typed HIR")
}

impl Module {
    pub fn verify(&self) -> Result<(), Error> {
        let main = self
            .functions
            .get(self.entry)
            .ok_or_else(|| invalid(Span::default()))?;
        if !main.params.is_empty() || main.result != Type::Unit {
            return Err(invalid(main.span));
        }
        for function in &self.functions {
            let bad = || invalid(function.span);
            if function.span.start > function.span.end {
                return Err(bad());
            }
            for ty in function.params.iter().chain([&function.result]) {
                checker::validate_type(ty, &function.span).map_err(|_| bad())?;
            }
            let mut all_slots = function.params.clone();
            let mut active = function
                .params
                .iter()
                .cloned()
                .map(Some)
                .collect::<Vec<_>>();
            let falls = verify_block(
                self,
                &function.statements,
                function.span,
                function.span,
                &function.result,
                &mut all_slots,
                &mut active,
                0,
            )?;
            if !function.is_extern_decl && falls && function.result != Type::Unit {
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
                        Op::Take(slot) => write!(out, "take {slot}"),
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

    /// Span-free canonical representation so English and Mongolian programs with
    /// identical semantics produce the exact same content hash even across nested blocks.
    pub fn canonical_dump(&self) -> String {
        let mut out = format!("module entry f{}\n", self.entry);
        for (idx, f) in self.functions.iter().enumerate() {
            writeln!(
                out,
                "fn f{idx} {:?} -> {:?} extern={} ad={:?}",
                f.params, f.result, f.is_extern_decl, f.ad_attr
            )
            .expect("String writer");
            write_canonical_stmts(&mut out, &f.statements, 1);
        }
        out
    }
}

fn write_canonical_stmts(out: &mut String, stmts: &[Statement], indent: usize) {
    let pad = "  ".repeat(indent);
    for stmt in stmts {
        for node in &stmt.ops {
            write!(out, "{pad}").expect("String writer");
            match &node.op {
                Op::Int(v) => write!(out, "int {v}"),
                Op::Float(v) => write!(out, "f64bits {v:016x}"),
                Op::Bool(v) => write!(out, "bool {v}"),
                Op::Str(v) => write!(out, "str {v:?}"),
                Op::Take(slot) => write!(out, "take {slot}"),
                op => write!(out, "{op:?}"),
            }
            .expect("String writer");
            writeln!(out, " : {:?}", node.ty).expect("String writer");
        }
        match &stmt.end {
            End::Each(id) => writeln!(out, "{pad}each {id}").expect("String writer"),
            End::Bind(slot, ann) => {
                writeln!(out, "{pad}bind {slot} {ann:?}").expect("String writer")
            }
            End::AssignTo(slot) => writeln!(out, "{pad}assign {slot}").expect("String writer"),
            End::TryBind(slot, ann) => {
                writeln!(out, "{pad}trybind {slot} {ann:?}").expect("String writer")
            }
            End::If {
                then_block,
                else_block,
            } => {
                writeln!(out, "{pad}if {{").expect("String writer");
                write_canonical_stmts(out, &then_block.statements, indent + 1);
                if let Some(eb) = else_block {
                    writeln!(out, "{pad}}} else {{").expect("String writer");
                    write_canonical_stmts(out, &eb.statements, indent + 1);
                }
                writeln!(out, "{pad}}}").expect("String writer");
            }
            End::For { binder, block } => {
                writeln!(out, "{pad}for {binder} {{").expect("String writer");
                write_canonical_stmts(out, &block.statements, indent + 1);
                writeln!(out, "{pad}}}").expect("String writer");
            }
            End::While { block } => {
                writeln!(out, "{pad}while {{").expect("String writer");
                write_canonical_stmts(out, &block.statements, indent + 1);
                writeln!(out, "{pad}}}").expect("String writer");
            }
            End::Spawn { block } => {
                writeln!(out, "{pad}spawn {{").expect("String writer");
                write_canonical_stmts(out, &block.statements, indent + 1);
                writeln!(out, "{pad}}}").expect("String writer");
            }
            End::Break => writeln!(out, "{pad}break").expect("String writer"),
            End::Continue => writeln!(out, "{pad}continue").expect("String writer"),
            End::Print => writeln!(out, "{pad}print").expect("String writer"),
            End::Return(has_val) => writeln!(out, "{pad}return {has_val}").expect("String writer"),
            End::Discard => writeln!(out, "{pad}discard").expect("String writer"),
        }
    }
}

fn add_slot(
    all_slots: &mut Vec<Type>,
    active: &mut Vec<Option<Type>>,
    id: usize,
    ty: Type,
    span: Span,
) -> Result<(), Error> {
    if id != all_slots.len() {
        return Err(invalid(span));
    }
    all_slots.push(ty.clone());
    active.resize_with(all_slots.len(), || None);
    active[id] = Some(ty);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn verify_block(
    module: &Module,
    statements: &[Statement],
    block_span: Span,
    function_span: Span,
    result: &Type,
    all_slots: &mut Vec<Type>,
    active: &mut Vec<Option<Type>>,
    loop_depth: usize,
) -> Result<bool, Error> {
    if block_span.start < function_span.start
        || block_span.end > function_span.end
        || block_span.start > block_span.end
    {
        return Err(invalid(block_span));
    }
    let mut falls = true;
    for statement in statements {
        if !falls {
            return Err(invalid(block_span));
        }
        let mut stack = Vec::new();
        for node in &statement.ops {
            if node.span.start < function_span.start
                || node.span.end > function_span.end
                || node.span.start > node.span.end
            {
                return Err(invalid(node.span));
            }
            node.verify(module, active, &mut stack)?;
            if let Op::Take(slot) = node.op {
                if active.get(slot).is_none_or(Option::is_none) {
                    return Err(invalid(node.span));
                }
                active[slot] = None;
            }
        }
        falls = match (&statement.end, stack.as_slice()) {
            (End::Each(id), [Type::Array(_) | Type::VectorI64])
                if module
                    .functions
                    .get(*id)
                    .is_some_and(|f| f.params == [Type::I64] && f.result == Type::Unit) =>
            {
                true
            }
            (End::TryBind(id, ann), [ty])
                if ty == result
                    && matches!(ty, Type::ResultI64 | Type::OptionI64)
                    && ann.as_ref().is_none_or(|a| *a == Type::I64) =>
            {
                add_slot(all_slots, active, *id, Type::I64, block_span)?;
                true
            }
            (End::Bind(id, ann), [ty]) if ann.as_ref().is_none_or(|t| t == ty) => {
                add_slot(all_slots, active, *id, ty.clone(), block_span)?;
                true
            }
            (End::AssignTo(id), [ty]) if all_slots.get(*id) == Some(ty) => true,
            (
                End::If {
                    then_block,
                    else_block,
                },
                [Type::Bool],
            ) => {
                let mut then_active = active.clone();
                let mut else_active = active.clone();
                let then_falls = verify_block(
                    module,
                    &then_block.statements,
                    then_block.span,
                    function_span,
                    result,
                    all_slots,
                    &mut then_active,
                    loop_depth,
                )?;
                let else_falls = if let Some(else_block) = else_block {
                    verify_block(
                        module,
                        &else_block.statements,
                        else_block.span,
                        function_span,
                        result,
                        all_slots,
                        &mut else_active,
                        loop_depth,
                    )?
                } else {
                    true
                };
                active.resize_with(all_slots.len(), || None);
                then_falls || else_falls
            }
            (End::For { binder, block }, [Type::Array(_) | Type::VectorI64]) => {
                let mut body_active = active.clone();
                add_slot(all_slots, &mut body_active, *binder, Type::I64, block.span)?;
                let _ = verify_block(
                    module,
                    &block.statements,
                    block.span,
                    function_span,
                    result,
                    all_slots,
                    &mut body_active,
                    loop_depth + 1,
                )?;
                active.resize_with(all_slots.len(), || None);
                true
            }
            (End::While { block }, [Type::Bool]) => {
                let mut body_active = active.clone();
                let _ = verify_block(
                    module,
                    &block.statements,
                    block.span,
                    function_span,
                    result,
                    all_slots,
                    &mut body_active,
                    loop_depth + 1,
                )?;
                active.resize_with(all_slots.len(), || None);
                true
            }
            (End::Spawn { block }, []) => {
                let mut body_active = active.clone();
                let _ = verify_block(
                    module,
                    &block.statements,
                    block.span,
                    function_span,
                    result,
                    all_slots,
                    &mut body_active,
                    0,
                )?;
                active.resize_with(all_slots.len(), || None);
                true
            }
            (End::Break, []) | (End::Continue, []) if loop_depth > 0 => false,
            (End::Print | End::Discard, [_]) => true,
            (End::Return(true), [ty]) if ty == result => false,
            (End::Return(false), []) if *result == Type::Unit => false,
            _ => return Err(invalid(block_span)),
        };
    }
    Ok(falls)
}

impl Node {
    fn verify(
        &self,
        module: &Module,
        slots: &[Option<Type>],
        stack: &mut Vec<Type>,
    ) -> Result<(), Error> {
        let bad = || invalid(self.span);
        let actual = match &self.op {
            Op::Int(_) => Type::I64,
            Op::Float(bits) if f64::from_bits(*bits).is_finite() => Type::F64,
            Op::Bool(_) => Type::Bool,
            Op::Str(_) => Type::String,
            Op::Read(slot) => slots.get(*slot).and_then(Clone::clone).ok_or_else(bad)?,
            Op::Take(slot) => {
                let ty = slots.get(*slot).and_then(Clone::clone).ok_or_else(bad)?;
                if !matches!(
                    ty,
                    Type::String
                        | Type::Tensor(_, _)
                        | Type::TensorBF16(_, _)
                        | Type::TensorFP16(_, _)
                        | Type::TensorDyn
                ) {
                    return Err(bad());
                }
                ty
            }
            Op::Neg => {
                let ty = stack.pop().ok_or_else(bad)?;
                if !matches!(
                    ty,
                    Type::I8
                        | Type::I16
                        | Type::I32
                        | Type::I64
                        | Type::F16
                        | Type::F32
                        | Type::F64
                        | Type::BF16
                        | Type::F8E4M3
                        | Type::I4
                        | Type::Trit
                ) {
                    return Err(bad());
                }
                ty
            }
            Op::Cast(to) => {
                let from = stack.pop().ok_or_else(bad)?;
                if !super::checker::is_numeric_type(&from) || !super::checker::is_numeric_type(to) {
                    return Err(bad());
                }
                to.clone()
            }
            Op::Not => {
                let ty = stack.pop().ok_or_else(bad)?;
                if ty != Type::Bool {
                    return Err(bad());
                }
                Type::Bool
            }
            Op::Binary(op) => {
                let right = stack.pop().ok_or_else(bad)?;
                let left = stack.pop().ok_or_else(bad)?;
                checker::binary_type(*op, &left, &right, &self.span).map_err(|_| bad())?
            }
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
            Op::Data(op, t, n) => {
                let start = stack.len().checked_sub(*n).ok_or_else(bad)?;
                let ty = op
                    .result(*t, &stack[start..], self.span)
                    .map_err(|_| bad())?;
                stack.truncate(start);
                ty
            }
            Op::Builtin(op, n) => {
                let i = stack.len().checked_sub(*n).ok_or_else(bad)?;
                let ty = op.result(&stack[i..], self.span).map_err(|_| bad())?;
                stack.truncate(i);
                ty
            }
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
