//! Checked temporary windows in MIR and a verified stack machine image.
use super::{area, checker, error, hir, CheckedProgram, MAX_DEPTH};
use crate::frontend::{Error, Span, Type, MAX_SOURCE_BYTES};
use std::{fmt::Write, ops::Range};
mod codec;
mod execute;
mod lower;
#[cfg(feature = "mlir")]
mod mlir;
pub use execute::{Limits, Statistics, Trap};
pub const MAX_BYTES: usize = 16 * 1024 * 1024;
const MAX_ITEMS: usize = 250_000;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Literal {
    Int(i64),
    Float(u64),
    Bool(bool),
    Text(String),
}
impl Literal {
    fn ty(&self) -> Type {
        match self {
            Self::Int(_) => Type::I64,
            Self::Float(_) => Type::F64,
            Self::Bool(_) => Type::Bool,
            Self::Text(_) => Type::String,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Statement,
    Enter(usize),
    Const(usize),
    Local(usize),
    Bind,
    TryBind,
    Each(usize),
    Drop,
    Print,
    Neg,
    I64,
    F64,
    Add,
    Sub,
    Mul,
    Div,
    Matmul,
    Tensor(usize, usize),
    Call(usize, usize),
    Eq,
    Lt,
    Not,
    And,
    Jump(usize),
    Branch(usize, usize),
    Return,
    UnitReturn,
    EnterConst(usize, usize),
    Case(usize, usize, usize),
    Data(usize, usize),
    Builtin(usize, usize),
}
impl Op {
    fn terminal(self) -> bool {
        matches!(
            self,
            Self::Jump(_) | Self::Branch(..) | Self::Return | Self::UnitReturn
        )
    }
    fn symbol(self) -> Option<char> {
        Some(match self {
            Self::Add => '+',
            Self::Sub => '-',
            Self::Mul => '*',
            Self::Div => '/',
            Self::Matmul => '@',
            _ => return None,
        })
    }
}
#[derive(Debug, Clone)]
struct Inst {
    op: Op,
    span: Span,
}
#[derive(Debug, Clone)]
struct Function<T> {
    params: Vec<Type>,
    result: Type,
    blocks: Vec<Vec<T>>,
}
#[derive(Debug, Clone)]
struct Module<T> {
    constants: Vec<Literal>,
    entry: usize,
    functions: Vec<Function<T>>,
}
#[derive(Debug)]
struct TypedInst {
    inst: Inst,
    inputs: Range<usize>,
    output: Option<(usize, Type)>,
}
pub struct Mir(Module<TypedInst>);
pub struct Executable(Module<Inst>);
fn invalid(s: &'static str) -> Error {
    error(&Span::default(), "E_BYTECODE", s)
}
trait Instruction {
    fn instruction(&self) -> &Inst;
}
impl Instruction for Inst {
    fn instruction(&self) -> &Inst {
        self
    }
}
impl Instruction for TypedInst {
    fn instruction(&self) -> &Inst {
        &self.inst
    }
}
impl Mir {
    pub fn verify(&self) -> Result<(), Error> {
        let mut ok = true;
        verify(&self.0, |f, b, pc, inputs, ty| {
            let t = &self.0.functions[f].blocks[b][pc];
            ok &= t.output == ty.map(|x| (inputs.start, x)) && t.inputs == inputs;
        })?;
        if ok {
            Ok(())
        } else {
            Err(invalid("inconsistent MIR temporary metadata"))
        }
    }
    pub fn dump(&self) -> String {
        format!("{:#?}", self.0)
    }
    pub fn compile(&self, optimize: bool) -> Result<Executable, Error> {
        self.verify()?;
        let mut functions = Vec::new();
        for f in &self.0.functions {
            let mut blocks = Vec::new();
            for b in &f.blocks {
                let mut out: Vec<Inst> = Vec::new();
                for t in b {
                    if optimize {
                        if let (Some(prev), Op::Const(k)) = (out.last_mut(), t.inst.op) {
                            if let Op::Enter(d) = prev.op {
                                if prev.span == t.inst.span {
                                    prev.op = Op::EnterConst(d, k);
                                    continue;
                                }
                            }
                        }
                    }
                    out.push(t.inst.clone());
                }
                blocks.push(out);
            }
            functions.push(Function {
                params: f.params.clone(),
                result: f.result.clone(),
                blocks,
            });
        }
        Executable::new(Module {
            entry: self.0.entry,
            constants: self.0.constants.clone(),
            functions,
        })
    }
}
impl Executable {
    fn new(m: Module<Inst>) -> Result<Self, Error> {
        verify(&m, |_, _, _, _, _| {})?;
        Ok(Self(m))
    }
    pub fn disassemble(&self) -> String {
        let version = codec::format_version(&self.0);
        let mut out = format!("MNBC {version} entry f{}\n", self.0.entry);
        for (id, k) in self.0.constants.iter().enumerate() {
            writeln!(out, "k{id} {k:?}").expect("String writer");
        }
        for (id, f) in self.0.functions.iter().enumerate() {
            writeln!(out, "f{id} {:?} -> {:?}", f.params, f.result).expect("String writer");
            for (b, block) in f.blocks.iter().enumerate() {
                for (pc, i) in block.iter().enumerate() {
                    writeln!(
                        out,
                        "  b{b}:{pc} {:?} @{}..{}",
                        i.op, i.span.start, i.span.end
                    )
                    .expect("String writer");
                }
            }
        }
        out
    }
}
fn verify<T: Instruction>(
    m: &Module<T>,
    mut record: impl FnMut(usize, usize, usize, Range<usize>, Option<Type>),
) -> Result<(), Error> {
    let main = m
        .functions
        .get(m.entry)
        .ok_or_else(|| invalid("invalid entry function"))?;
    if !main.params.is_empty() || main.result != Type::Unit {
        return Err(invalid("invalid entry signature"));
    }
    for k in &m.constants {
        if matches!(k,Literal::Float(bits) if !f64::from_bits(*bits).is_finite()) {
            return Err(invalid("nonfinite literal"));
        }
    }
    for (fi, f) in m.functions.iter().enumerate() {
        for ty in f.params.iter().chain([&f.result]) {
            checker::validate_type(ty, &Span::default())?;
        }
        if f.blocks.is_empty() {
            return Err(invalid("function without entry block"));
        }
        for (bi, b) in f.blocks.iter().enumerate() {
            if b.is_empty() {
                return Err(invalid("empty basic block"));
            }
            let mut stack: Vec<Type> = Vec::new();
            let mut locals = Vec::new();
            for (pc, line) in b.iter().enumerate() {
                let i = line.instruction();
                let fail = || {
                    error(
                        &i.span,
                        "E_BYTECODE",
                        "invalid instruction operands or types",
                    )
                };
                if i.span.start > i.span.end
                    || i.span.end > MAX_SOURCE_BYTES
                    || i.op.terminal() != (pc + 1 == b.len())
                {
                    return Err(fail());
                }
                use Op::*;
                let count = match i.op {
                    Print | Drop | Bind | TryBind | Neg | I64 | F64 | Return | Branch(..) | Not => {
                        1
                    }
                    Eq | Lt | And | Add | Sub | Div | Mul | Matmul => 2,
                    Each(_) | Case(..) | Data(..) => 1,
                    Builtin(_, n) => n,
                    Tensor(r, c) => area(r, c, &i.span)?,
                    Call(id, d) if d <= MAX_DEPTH => {
                        m.functions.get(id).ok_or_else(fail)?.params.len()
                    }
                    Call(..) => return Err(fail()),
                    _ => 0,
                };
                let end = stack.len();
                let start = end.checked_sub(count).ok_or_else(fail)?;
                let args = &stack[start..];
                let output = match i.op {
                    Enter(d) | EnterConst(d, _) if d > MAX_DEPTH => return Err(fail()),
                    Const(k) | EnterConst(_, k) => Some(m.constants.get(k).ok_or_else(fail)?.ty()),
                    Local(k) => Some(
                        if k < f.params.len() {
                            &f.params[k]
                        } else {
                            locals.get(k - f.params.len()).ok_or_else(fail)?
                        }
                        .clone(),
                    ),
                    Case(a, b, d) if d <= MAX_DEPTH => {
                        let Type::Data(layout) = args[0] else {
                            return Err(fail());
                        };
                        let l = m.functions.get(a).ok_or_else(fail)?;
                        let r = m.functions.get(b).ok_or_else(fail)?;
                        if !layout.sum
                            || l.params != [layout.scalar.ty()]
                            || r.params != l.params
                            || r.result != l.result
                        {
                            return Err(fail());
                        }
                        Some(l.result.clone())
                    }
                    Data(id, t) => Some(
                        crate::frontend::DataOp::decode(id)
                            .ok_or_else(fail)?
                            .result(
                                crate::frontend::DataType::decode(t).ok_or_else(fail)?,
                                &args[0],
                                i.span,
                            )
                            .map_err(|_| fail())?,
                    ),
                    Builtin(id, _) => Some(
                        crate::frontend::Builtin::from_id(id)
                            .ok_or_else(fail)?
                            .result(args, i.span)
                            .map_err(|_| fail())?,
                    ),
                    Each(id)
                        if start == 0
                            && matches!(args[0], Type::Array(_) | Type::VectorI64)
                            && m.functions.get(id).is_some_and(|f| {
                                f.params == [Type::I64] && f.result == Type::Unit
                            }) =>
                    {
                        None
                    }
                    TryBind
                        if start == 0
                            && args[0] == f.result
                            && matches!(f.result, Type::OptionI64 | Type::ResultI64) =>
                    {
                        locals.push(Type::I64);
                        None
                    }
                    Bind => {
                        locals.push(args[0].clone());
                        None
                    }
                    Neg | I64 | F64 if matches!(args[0], Type::I64 | Type::F64) => {
                        Some(match i.op {
                            I64 => Type::I64,
                            F64 => Type::F64,
                            _ => args[0].clone(),
                        })
                    }
                    Call(id, _) if args == m.functions[id].params => {
                        Some(m.functions[id].result.clone())
                    }
                    Tensor(r, c) if args.iter().all(|t| *t == Type::F64) => {
                        Some(Type::Tensor(r, c))
                    }
                    Eq | Lt if args[0] == args[1] && matches!(args[0], Type::I64 | Type::F64) => {
                        Some(Type::Bool)
                    }
                    Not | And if args.iter().all(|t| *t == Type::Bool) => Some(Type::Bool),
                    op if op.symbol().is_some() => Some(checker::binary_type(
                        op.symbol().ok_or_else(fail)?,
                        &args[0],
                        &args[1],
                        &i.span,
                    )?),
                    Branch(y, n)
                        if y < f.blocks.len()
                            && n < f.blocks.len()
                            && args[0] == Type::Bool
                            && start == 0 =>
                    {
                        None
                    }
                    Jump(n) if n < f.blocks.len() && start == 0 => None,
                    Return if args[0] == f.result && start == 0 => None,
                    UnitReturn if f.result == Type::Unit && start == 0 => None,
                    Statement | Enter(_) | Print | Drop => None,
                    _ => return Err(fail()),
                };
                record(fi, bi, pc, start..end, output.clone());
                stack.truncate(start);
                if let Some(t) = output {
                    stack.push(t);
                }
            }
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests;
