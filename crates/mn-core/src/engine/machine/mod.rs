//! Checked temporary windows in MIR and a verified stack machine image.
use super::{area, checker, error, hir, CheckedProgram, MAX_DEPTH};
use crate::frontend::{Error, Span, Type, MAX_SOURCE_BYTES};
use std::{collections::VecDeque, fmt::Write, ops::Range};
mod codec;
#[cfg(all(unix, target_endian = "little"))]
pub(super) mod cuda;
mod execute;
mod jit;
mod lower;
#[cfg(feature = "mlir")]
pub mod mlir;
pub use execute::{Limits, Statistics, Trap};
pub use jit::JitMode;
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
    Take(usize),
    Bind,
    BindAt(usize),
    AssignAt(usize),
    TryBind,
    TryBindAt(usize),
    Each(usize),
    Drop,
    Print,
    Neg,
    I64,
    F64,
    U8,
    U16,
    U32,
    U64,
    F16,
    F32,
    BF16,
    I8,
    I16,
    I32,
    F8E4M3,
    I4,
    Trit,
    Add,
    Sub,
    Mul,
    Div,
    Matmul,
    Tensor(usize, usize),
    Call(usize, usize),
    Spawn(usize, usize),
    Eq,
    Lt,
    Le,
    Gt,
    Ge,
    Ne,
    Not,
    And,
    Or,
    Jump(usize),
    Branch(usize, usize),
    Return,
    UnitReturn,
    EnterConst(usize, usize),
    Case(usize, usize, usize),
    Data(usize, usize, usize),
    Builtin(usize, usize),
    ForEnter(usize, usize, usize),
    ForNext(usize, usize, usize),
    ClearIter,
    Unreachable,
}
impl Op {
    #[allow(clippy::match_like_matches_macro)]
    fn terminal(self) -> bool {
        if let Self::Jump(_)
        | Self::Branch(..)
        | Self::Return
        | Self::UnitReturn
        | Self::ForEnter(..)
        | Self::ForNext(..)
        | Self::Unreachable = self
        {
            true
        } else {
            false
        }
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
            crate::engine::verifiers::verify_tensor_type(ty, crate::engine::MAX_ELEMENTS)?;
        }
        if f.blocks.is_empty() {
            return Err(invalid("function without entry block"));
        }
        // Active SSA/CFG terminator & reachability/dominator verification (D04).
        let has_anon_bind = f
            .blocks
            .iter()
            .flatten()
            .any(|x| matches!(x.instruction().op, Op::Bind | Op::TryBind));
        crate::engine::verifiers::verify_cfg_dominance(
            f.blocks.len(),
            f.params.len(),
            |b| match f.blocks[b].last().map(|x| x.instruction().op) {
                Some(Op::Jump(t)) => vec![t],
                Some(Op::Branch(y, n)) => vec![y, n],
                Some(Op::ForEnter(_, body, exit)) | Some(Op::ForNext(_, body, exit)) => {
                    vec![body, exit]
                }
                _ => Vec::new(),
            },
            |b| {
                f.blocks[b]
                    .last()
                    .is_some_and(|x| x.instruction().op.terminal())
            },
            |b| {
                let mut defs = Vec::new();
                for inst in &f.blocks[b] {
                    match inst.instruction().op {
                        Op::BindAt(s) | Op::TryBindAt(s) | Op::AssignAt(s) => defs.push(s),
                        Op::ForEnter(s, ..) | Op::ForNext(s, ..) => defs.push(s),
                        _ => {}
                    }
                }
                defs
            },
            |b| {
                if has_anon_bind {
                    return Vec::new();
                }
                let mut uses = Vec::new();
                for inst in &f.blocks[b] {
                    match inst.instruction().op {
                        Op::Local(s) | Op::Take(s) => uses.push(s),
                        _ => {}
                    }
                }
                uses
            },
        )?;
        // Verify definite local initialization along every reachable CFG path before
        // checking types. A type discovered in one branch must not make a local look
        // initialized in a sibling branch.
        verify_definite_locals(f)?;

        // Verify blocks in construction order while carrying local slot types.
        // Structured lowering assigns stable absolute slots, so branches may leave
        // holes until a later BindAt/ForEnter initializes them.
        let mut function_locals_types: Vec<Option<Type>> = Vec::new();
        for (bi, b) in f.blocks.iter().enumerate() {
            if b.is_empty() {
                return Err(invalid("empty block"));
            }
            let mut stack: Vec<Type> = Vec::new();
            let mut locals = function_locals_types.clone();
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
                    Print | Drop | Bind | BindAt(_) | AssignAt(_) | TryBind | TryBindAt(_)
                    | Neg | I64 | F64 | U8 | U16 | U32 | U64 | F16 | F32 | BF16 | I8 | I16
                    | I32 | F8E4M3 | I4 | Trit | Return | Branch(..) | Not => 1,
                    ClearIter | Unreachable => 0,
                    Eq | Lt | Le | Gt | Ge | Ne | And | Or | Add | Sub | Div | Mul | Matmul => 2,
                    Each(_) | Case(..) | ForEnter(..) => 1,
                    Data(_, _, n) => n,
                    ForNext(..) => 0,
                    Builtin(_, n) => n,
                    Tensor(r, c) => area(r, c, &i.span)?,
                    Call(id, d) if d <= MAX_DEPTH => {
                        m.functions.get(id).ok_or_else(fail)?.params.len()
                    }
                    Spawn(id, d) if d <= MAX_DEPTH => {
                        m.functions.get(id).ok_or_else(fail)?.params.len()
                    }
                    Call(..) | Spawn(..) => return Err(fail()),
                    _ => 0,
                };
                let end = stack.len();
                let start = end.checked_sub(count).ok_or_else(fail)?;
                let args = &stack[start..];
                let output = match i.op {
                    Enter(d) | EnterConst(d, _) if d > MAX_DEPTH => return Err(fail()),
                    Const(k) | EnterConst(_, k) => Some(m.constants.get(k).ok_or_else(fail)?.ty()),
                    Local(k) => Some(if k < f.params.len() {
                        f.params[k].clone()
                    } else {
                        locals
                            .get(k - f.params.len())
                            .and_then(Clone::clone)
                            .ok_or_else(fail)?
                    }),
                    Take(k) => {
                        let ty = if k < f.params.len() {
                            f.params[k].clone()
                        } else {
                            locals
                                .get(k - f.params.len())
                                .and_then(Clone::clone)
                                .ok_or_else(fail)?
                        };
                        if !matches!(
                            ty,
                            Type::String
                                | Type::Tensor(_, _)
                                | Type::TensorBF16(_, _)
                                | Type::TensorFP16(_, _)
                                | Type::TensorDyn
                        ) {
                            return Err(fail());
                        }
                        Some(ty)
                    }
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
                    Data(id, t, _) => {
                        let layout = crate::frontend::DataType::decode(t).ok_or_else(fail)?;
                        let result = crate::frontend::DataOp::decode(id)
                            .ok_or_else(fail)?
                            .result(layout, args, i.span)
                            .map_err(|_| fail())?;
                        Some(result)
                    }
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
                        locals.push(Some(Type::I64));
                        None
                    }
                    TryBindAt(slot)
                        if start == 0
                            && args[0] == f.result
                            && matches!(f.result, Type::OptionI64 | Type::ResultI64)
                            && slot >= f.params.len() =>
                    {
                        let index = slot - f.params.len();
                        if locals.len() <= index {
                            locals.resize(index + 1, None);
                        }
                        locals[index] = Some(Type::I64);
                        None
                    }
                    Bind => {
                        locals.push(Some(args[0].clone()));
                        None
                    }
                    BindAt(slot) if start == 0 && slot >= f.params.len() => {
                        let index = slot - f.params.len();
                        if locals.len() <= index {
                            locals.resize(index + 1, None);
                        }
                        locals[index] = Some(args[0].clone());
                        None
                    }
                    AssignAt(slot) if start == 0 && slot >= f.params.len() => {
                        let index = slot - f.params.len();
                        if locals.len() <= index {
                            locals.resize(index + 1, None);
                        }
                        // Reassignment must preserve the declared slot type.
                        if locals[index].as_ref().is_some_and(|t| *t != args[0]) {
                            return Err(fail());
                        }
                        locals[index] = Some(args[0].clone());
                        None
                    }
                    Neg | I64 | F64 | U8 | U16 | U32 | U64 | F16 | F32 | BF16 | I8 | I16 | I32
                    | F8E4M3 | I4 | Trit
                        if checker::is_numeric_type(&args[0]) =>
                    {
                        Some(match i.op {
                            I64 => Type::I64,
                            F64 => Type::F64,
                            U8 => Type::U8,
                            U16 => Type::U16,
                            U32 => Type::U32,
                            U64 => Type::U64,
                            F16 => Type::F16,
                            F32 => Type::F32,
                            BF16 => Type::BF16,
                            I8 => Type::I8,
                            I16 => Type::I16,
                            I32 => Type::I32,
                            F8E4M3 => Type::F8E4M3,
                            I4 => Type::I4,
                            Trit => Type::Trit,
                            _ => args[0].clone(),
                        })
                    }
                    Call(id, _) if args == m.functions[id].params => {
                        Some(m.functions[id].result.clone())
                    }
                    Spawn(id, _)
                        if args == m.functions[id].params
                            && m.functions[id].result == Type::Unit =>
                    {
                        None
                    }
                    Tensor(r, c) if args.iter().all(|t| *t == Type::F64) => {
                        Some(Type::Tensor(r, c))
                    }
                    Eq | Ne
                        if args[0] == args[1]
                            && (checker::is_numeric_type(&args[0])
                                || matches!(args[0], Type::Bool | Type::String)) =>
                    {
                        Some(Type::Bool)
                    }
                    Lt | Le | Gt | Ge
                        if args[0] == args[1] && checker::is_numeric_type(&args[0]) =>
                    {
                        Some(Type::Bool)
                    }
                    Not | And | Or if args.iter().all(|t| *t == Type::Bool) => Some(Type::Bool),
                    op if op.symbol().is_some() => Some(checker::binary_type(
                        op.symbol().ok_or_else(fail)?,
                        &args[0],
                        &args[1],
                        &i.span,
                    )?),
                    ForEnter(binder, body, exit)
                        if start == 0
                            && matches!(args[0], Type::Array(_) | Type::VectorI64)
                            && binder >= f.params.len()
                            && body < f.blocks.len()
                            && exit < f.blocks.len()
                            && {
                                let index = binder - f.params.len();
                                if locals.len() <= index {
                                    locals.resize(index + 1, None);
                                }
                                match &locals[index] {
                                    Some(Type::I64) | Option::None => {
                                        locals[index] = Some(Type::I64);
                                        true
                                    }
                                    _ => false,
                                }
                            } =>
                    {
                        None
                    }
                    ForNext(binder, body, exit)
                        if start == 0
                            && binder >= f.params.len()
                            && body < f.blocks.len()
                            && exit < f.blocks.len()
                            && {
                                let index = binder - f.params.len();
                                locals.get(index) == Some(&Some(Type::I64))
                            } =>
                    {
                        None
                    }
                    ClearIter | Unreachable if start == 0 => None,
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
                if locals.len() > function_locals_types.len() {
                    function_locals_types.resize(locals.len(), None);
                }
                for (slot, ty) in locals.iter().enumerate() {
                    if ty.is_some() {
                        if function_locals_types[slot].is_some()
                            && function_locals_types[slot] != *ty
                        {
                            return Err(fail());
                        }
                        function_locals_types[slot] = ty.clone();
                    }
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone)]
struct LocalState {
    initialized: Vec<bool>,
    length: Option<usize>,
}

impl LocalState {
    fn initialize(&mut self, slot: usize) -> Result<(), Error> {
        if slot >= self.initialized.len() {
            return Err(invalid("local slot exceeds verifier limit"));
        }
        self.initialized[slot] = true;
        self.length = self.length.map(|length| length.max(slot + 1));
        Ok(())
    }
}

fn merge_local_state(current: &mut Option<LocalState>, incoming: LocalState) -> bool {
    let Some(current) = current else {
        *current = Some(incoming);
        return true;
    };
    let mut changed = false;
    for (initialized, incoming) in current
        .initialized
        .iter_mut()
        .zip(incoming.initialized.iter().copied())
    {
        let merged = *initialized && incoming;
        if *initialized != merged {
            *initialized = merged;
            changed = true;
        }
    }
    let length = (current.length == incoming.length)
        .then_some(current.length)
        .flatten();
    if current.length != length {
        current.length = length;
        changed = true;
    }
    changed
}

fn enqueue_local_state(
    incoming: &mut [Option<LocalState>],
    queue: &mut VecDeque<usize>,
    target: usize,
    state: LocalState,
) -> Result<(), Error> {
    let slot = incoming
        .get_mut(target)
        .ok_or_else(|| invalid("invalid control-flow target"))?;
    if merge_local_state(slot, state) {
        queue.push_back(target);
    }
    Ok(())
}

/// Check local reads against definite initialization on every reachable CFG path.
///
/// The type verifier records local types in construction order, which is enough for
/// well-formed straight-line MIR but is not a definite-initialization proof across
/// branches. This pass keeps that proof separate and intersects states at joins.
fn verify_definite_locals<T: Instruction>(f: &Function<T>) -> Result<(), Error> {
    if f.params.len() > MAX_ITEMS || f.blocks.len() > MAX_ITEMS {
        return Err(invalid("function exceeds verifier limit"));
    }

    let mut local_count = f.params.len();
    let mut implicit_slots = 0usize;
    for block in &f.blocks {
        if block.is_empty() {
            return Err(invalid("empty block"));
        }
        for line in block {
            match line.instruction().op {
                Op::Bind | Op::TryBind => {
                    implicit_slots = implicit_slots
                        .checked_add(1)
                        .ok_or_else(|| invalid("local slot count overflow"))?;
                }
                Op::Local(slot)
                | Op::Take(slot)
                | Op::BindAt(slot)
                | Op::AssignAt(slot)
                | Op::TryBindAt(slot)
                | Op::ForEnter(slot, ..)
                | Op::ForNext(slot, ..) => {
                    let end = slot
                        .checked_add(1)
                        .ok_or_else(|| invalid("local slot overflow"))?;
                    local_count = local_count.max(end);
                }
                _ => {}
            }
        }
    }
    local_count = local_count
        .checked_add(implicit_slots)
        .filter(|count| *count <= MAX_ITEMS)
        .ok_or_else(|| invalid("local slot count exceeds verifier limit"))?;

    let mut initial = LocalState {
        initialized: vec![false; local_count],
        length: Some(f.params.len()),
    };
    for initialized in initial.initialized.iter_mut().take(f.params.len()) {
        *initialized = true;
    }

    let mut incoming = vec![None; f.blocks.len()];
    let mut queue = VecDeque::new();
    incoming[0] = Some(initial);
    queue.push_back(0);

    while let Some(block_id) = queue.pop_front() {
        let mut state = incoming[block_id]
            .clone()
            .ok_or_else(|| invalid("missing CFG state"))?;
        let block = &f.blocks[block_id];
        for (pc, line) in block.iter().enumerate() {
            let i = line.instruction();
            if i.op.terminal() != (pc + 1 == block.len()) {
                return Err(invalid("invalid block terminator"));
            }
            match i.op {
                Op::Local(slot) => {
                    if !state.initialized.get(slot).copied().unwrap_or(false) {
                        return Err(invalid("read of uninitialized local"));
                    }
                }
                Op::Take(slot) => {
                    if !state.initialized.get(slot).copied().unwrap_or(false) {
                        return Err(invalid("move of uninitialized local"));
                    }
                    state.initialized[slot] = false;
                }
                Op::Bind | Op::TryBind => {
                    let slot = state
                        .length
                        .ok_or_else(|| invalid("ambiguous implicit local slot"))?;
                    state.initialize(slot)?;
                    state.length = Some(
                        slot.checked_add(1)
                            .ok_or_else(|| invalid("local slot overflow"))?,
                    );
                }
                Op::BindAt(slot) | Op::AssignAt(slot) | Op::TryBindAt(slot) => {
                    if slot < f.params.len() {
                        return Err(invalid("binding cannot overwrite a parameter"));
                    }
                    state.initialize(slot)?;
                }
                Op::ForEnter(binder, body, exit) => {
                    if binder < f.params.len() {
                        return Err(invalid("loop binder cannot overwrite a parameter"));
                    }
                    let mut body_state = state.clone();
                    body_state.initialize(binder)?;
                    enqueue_local_state(&mut incoming, &mut queue, body, body_state)?;
                    enqueue_local_state(&mut incoming, &mut queue, exit, state.clone())?;
                }
                Op::ForNext(binder, body, exit) => {
                    if !state.initialized.get(binder).copied().unwrap_or(false) {
                        return Err(invalid("loop binder is uninitialized"));
                    }
                    enqueue_local_state(&mut incoming, &mut queue, body, state.clone())?;
                    enqueue_local_state(&mut incoming, &mut queue, exit, state.clone())?;
                }
                Op::Jump(target) => {
                    enqueue_local_state(&mut incoming, &mut queue, target, state.clone())?;
                }
                Op::Branch(yes, no) => {
                    enqueue_local_state(&mut incoming, &mut queue, yes, state.clone())?;
                    enqueue_local_state(&mut incoming, &mut queue, no, state.clone())?;
                }
                Op::Return | Op::UnitReturn | Op::Unreachable => {}
                _ => {}
            }
            if i.op.terminal() {
                break;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
