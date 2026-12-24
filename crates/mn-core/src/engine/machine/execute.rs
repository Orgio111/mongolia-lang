use super::*;
use crate::engine::{
    tensor::allocate,
    values::{self, Fuel, Value},
    MAX_STEPS,
};
use std::{borrow::Cow, rc::Rc};

fn grow_vec<T>(vec: &mut Vec<T>, extra: usize, limit: usize, span: &Span) -> Result<(), Error> {
    let needed = vec
        .len()
        .checked_add(extra)
        .filter(|&n| n <= limit)
        .ok_or_else(|| error(span, "E_LIMIT", "collection exceeds limit"))?;
    if vec.capacity() < needed {
        let target = vec
            .capacity()
            .saturating_mul(2)
            .max(needed)
            .max(16)
            .min(limit);
        let additional = target.saturating_sub(vec.len());
        vec.try_reserve_exact(additional)
            .map_err(|_| error(span, "E_ALLOCATION", "collection allocation failed"))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn try_cow_builtin<'a>(
    op: crate::frontend::Builtin,
    start: usize,
    next_assign: Option<usize>,
    stack: &mut Vec<Value<'a>>,
    locals: &mut [Value<'a>],
    moved: &[bool],
    fuel: &mut Fuel,
    span: &Span,
) -> Option<Result<Value<'a>, Error>> {
    use crate::frontend::Builtin::{Append, Push, SetAt};
    if !matches!(op, Push | SetAt | Append) {
        return None;
    }
    let slot = next_assign?;
    if slot >= locals.len() || moved.get(slot).copied().unwrap_or(false) {
        return None;
    }
    let limit = crate::engine::host::active_collection_limit();
    let args = stack.get(start..)?;
    match (op, args, &locals[slot]) {
        (Push, [Value::Seq(arg0), Value::Int(n)], Value::Seq(loc))
            if Rc::ptr_eq(arg0, loc) && Rc::strong_count(loc) == 2 =>
        {
            let val = *n;
            if let Err(e) = fuel.tick(1, span) {
                return Some(Err(e));
            }
            let mut saved = std::mem::replace(&mut locals[slot], Value::Unit);
            stack.truncate(start);
            let res = if let Value::Seq(ref mut rc) = saved {
                let vec = Rc::make_mut(rc);
                match grow_vec(vec, 1, limit, span) {
                    Ok(()) => {
                        vec.push(val);
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            } else {
                Ok(())
            };
            match res {
                Ok(()) => Some(Ok(saved)),
                Err(e) => {
                    locals[slot] = saved;
                    Some(Err(e))
                }
            }
        }
        (Push, [Value::Bytes(arg0), Value::Int(n)], Value::Bytes(loc))
            if Rc::ptr_eq(arg0, loc) && Rc::strong_count(loc) == 2 =>
        {
            let byte = match u8::try_from(*n) {
                Ok(b) => b,
                Err(_) => return Some(Err(error(span, "E_TYPE", "byte outside 0..=255"))),
            };
            if let Err(e) = fuel.tick(1, span) {
                return Some(Err(e));
            }
            let mut saved = std::mem::replace(&mut locals[slot], Value::Unit);
            stack.truncate(start);
            let res = if let Value::Bytes(ref mut rc) = saved {
                let vec = Rc::make_mut(rc);
                match grow_vec(vec, 1, limit, span) {
                    Ok(()) => {
                        vec.push(byte);
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            } else {
                Ok(())
            };
            match res {
                Ok(()) => Some(Ok(saved)),
                Err(e) => {
                    locals[slot] = saved;
                    Some(Err(e))
                }
            }
        }
        (SetAt, [Value::Seq(arg0), Value::Int(i), Value::Int(n)], Value::Seq(loc))
            if Rc::ptr_eq(arg0, loc) && Rc::strong_count(loc) == 2 =>
        {
            let idx = match usize::try_from(*i).ok().filter(|&k| k < loc.len()) {
                Some(k) => k,
                None => return Some(Err(error(span, "E_INDEX", "vector index out of bounds"))),
            };
            let val = *n;
            if let Err(e) = fuel.tick(1, span) {
                return Some(Err(e));
            }
            let mut saved = std::mem::replace(&mut locals[slot], Value::Unit);
            stack.truncate(start);
            if let Value::Seq(ref mut rc) = saved {
                Rc::make_mut(rc)[idx] = val;
            }
            Some(Ok(saved))
        }
        (SetAt, [Value::Bytes(arg0), Value::Int(i), Value::Int(n)], Value::Bytes(loc))
            if Rc::ptr_eq(arg0, loc) && Rc::strong_count(loc) == 2 =>
        {
            let idx = match usize::try_from(*i).ok().filter(|&k| k < loc.len()) {
                Some(k) => k,
                None => {
                    return Some(Err(error(
                        span,
                        "E_INDEX",
                        "byte vector index out of bounds",
                    )))
                }
            };
            let byte = match u8::try_from(*n) {
                Ok(b) => b,
                Err(_) => return Some(Err(error(span, "E_TYPE", "byte outside 0..=255"))),
            };
            if let Err(e) = fuel.tick(1, span) {
                return Some(Err(e));
            }
            let mut saved = std::mem::replace(&mut locals[slot], Value::Unit);
            stack.truncate(start);
            if let Value::Bytes(ref mut rc) = saved {
                Rc::make_mut(rc)[idx] = byte;
            }
            Some(Ok(saved))
        }
        (Append, [Value::Seq(a), Value::Seq(b)], Value::Seq(loc))
            if Rc::ptr_eq(a, loc) && Rc::strong_count(loc) == 2 =>
        {
            let b_len = b.len();
            if loc.len().checked_add(b_len).is_none_or(|t| t > limit) {
                return Some(Err(error(span, "E_LIMIT", "collection exceeds limit")));
            }
            if let Err(e) = fuel.tick(b_len.max(1), span) {
                return Some(Err(e));
            }
            let Some(Value::Seq(other)) = stack.pop() else {
                return None;
            };
            let mut saved = std::mem::replace(&mut locals[slot], Value::Unit);
            stack.truncate(start);
            let res = if let Value::Seq(ref mut rc) = saved {
                let vec = Rc::make_mut(rc);
                match grow_vec(vec, b_len, limit, span) {
                    Ok(()) => {
                        vec.extend_from_slice(&other);
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            } else {
                Ok(())
            };
            match res {
                Ok(()) => Some(Ok(saved)),
                Err(e) => {
                    locals[slot] = saved;
                    Some(Err(e))
                }
            }
        }
        (Append, [Value::Bytes(a), Value::Bytes(b)], Value::Bytes(loc))
            if Rc::ptr_eq(a, loc) && Rc::strong_count(loc) == 2 =>
        {
            let b_len = b.len();
            if loc.len().checked_add(b_len).is_none_or(|t| t > limit) {
                return Some(Err(error(span, "E_LIMIT", "collection exceeds limit")));
            }
            if let Err(e) = fuel.tick(b_len.max(1), span) {
                return Some(Err(e));
            }
            let Some(Value::Bytes(other)) = stack.pop() else {
                return None;
            };
            let mut saved = std::mem::replace(&mut locals[slot], Value::Unit);
            stack.truncate(start);
            let res = if let Value::Bytes(ref mut rc) = saved {
                let vec = Rc::make_mut(rc);
                match grow_vec(vec, b_len, limit, span) {
                    Ok(()) => {
                        vec.extend_from_slice(&other);
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            } else {
                Ok(())
            };
            match res {
                Ok(()) => Some(Ok(saved)),
                Err(e) => {
                    locals[slot] = saved;
                    Some(Err(e))
                }
            }
        }
        _ => None,
    }
}
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub instructions: usize,
    pub tensor_bytes: usize,
    pub live_values: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            instructions: 4 * MAX_STEPS,
            tensor_bytes: 32 * 1024 * 1024,
            live_values: 250_000,
        }
    }
}
#[derive(Default, Debug)]
pub struct Statistics {
    pub instructions: usize,
    pub tensor_bytes: usize,
    pub peak_frames: usize,
    pub peak_values: usize,
}
#[derive(Debug)]
pub struct Trap {
    pub error: Error,
    pub frames: Vec<(usize, usize, usize)>,
}
struct Frame<'a> {
    id: usize,
    block: usize,
    pc: usize,
    depth: usize,
    suspended: usize,
    iteration: Option<(std::rc::Rc<Vec<i64>>, usize)>,
    for_iterations: Vec<(std::rc::Rc<Vec<i64>>, usize)>,
    locals: Vec<Value<'a>>,
    moved: Vec<bool>,
    stack: Vec<Value<'a>>,
}
impl<'a> Frame<'a> {
    fn new(id: usize, depth: usize, suspended: usize, locals: Vec<Value<'a>>) -> Self {
        Self {
            id,
            block: 0,
            pc: 0,
            depth,
            suspended,
            iteration: None,
            for_iterations: Vec::new(),
            moved: vec![false; locals.len()],
            locals,
            stack: Vec::new(),
        }
    }
    fn pop(&mut self) -> Result<Value<'a>, Error> {
        self.stack
            .pop()
            .ok_or_else(|| invalid("operand stack underflow"))
    }
    fn jump(&mut self, b: usize) {
        self.block = b;
        self.pc = 0;
    }
}
pub(super) fn charge_tensor(
    stats: &mut Statistics,
    n: usize,
    limits: Limits,
    s: &Span,
) -> Result<(), Error> {
    stats.tensor_bytes = n
        .checked_mul(8)
        .and_then(|v| stats.tensor_bytes.checked_add(v))
        .filter(|&v| v <= limits.tensor_bytes)
        .ok_or_else(|| error(s, "E_LIMIT", "VM tensor allocation budget exceeded"))?;
    Ok(())
}
fn constant(k: &Literal) -> Value<'_> {
    match k {
        Literal::Int(x) => Value::Int(*x),
        Literal::Float(x) => Value::Float(f64::from_bits(*x)),
        Literal::Bool(x) => Value::Bool(*x),
        Literal::Text(s) => Value::Str(Cow::Borrowed(s)),
    }
}
fn local_end(slot: usize, limits: Limits) -> Result<usize, Error> {
    slot.checked_add(1)
        .filter(|end| *end <= limits.live_values)
        .ok_or_else(|| error(&Span::default(), "E_LIMIT", "VM local limit exceeded"))
}
impl Executable {
    pub fn run(&self) -> Result<String, Error> {
        self.execute(Limits::default())
            .map(|(s, _)| s)
            .map_err(|t| t.error)
    }
    /// Run with explicit newline-separated arguments, never the host command line.
    pub fn run_with_args(&self, args: &[String]) -> Result<String, Error> {
        crate::engine::host::with_args(args, || self.run())
    }
    pub(crate) fn run_bootstrap_inner(
        &self,
        budget: crate::engine::host::BootstrapBudget,
    ) -> Result<String, Error> {
        let limits = Limits {
            instructions: budget.max_steps.saturating_mul(4),
            tensor_bytes: 256 * 1024 * 1024,
            live_values: 2_000_000,
        };
        self.execute(limits).map(|(s, _)| s).map_err(|t| t.error)
    }
    pub fn execute(&self, limits: Limits) -> Result<(String, Statistics), Trap> {
        self.execute_traced(limits, |_, _, _, _| {})
    }
    pub fn execute_traced(
        &self,
        limits: Limits,
        mut trace: impl FnMut(usize, usize, usize, Span),
    ) -> Result<(String, Statistics), Trap> {
        self.execute_on2(
            limits,
            move |f, b, i, s, _| trace(f, b, i, s),
            None,
            #[cfg(all(unix, target_endian = "little"))]
            None,
        )
    }
    pub fn execute_traced_locals(
        &self,
        limits: Limits,
        mut trace: impl FnMut(usize, usize, usize, Span, &[String]),
    ) -> Result<(String, Statistics), Trap> {
        self.execute_on2(
            limits,
            move |f, b, i, s, locals| {
                let snapshot: Vec<_> = locals
                    .iter()
                    .map(|val| {
                        let mut text = String::new();
                        let _ = val.print_line(&mut text, &Span::default());
                        text.trim_end_matches('\n').to_owned()
                    })
                    .collect();
                trace(f, b, i, s, &snapshot)
            },
            None,
            #[cfg(all(unix, target_endian = "little"))]
            None,
        )
    }
    #[cfg(not(all(unix, target_endian = "little")))]
    pub fn run_cuda(&self, worker: &std::path::Path) -> Result<String, Error> {
        let session = crate::engine::device::Session::new(worker, &Span::default())?;
        let result = self.execute_on2(
            Limits::default(),
            |_, _, _, _, _| {},
            Some(crate::engine::device::Worker::Cuda(&session)),
        );
        let cleanup = session.finish(&Span::default());
        let (text, _) = result.map_err(|trap| trap.error)?;
        cleanup?;
        Ok(text)
    }
    pub fn run_webgpu(&self, worker: &std::path::Path) -> Result<String, Error> {
        self.execute_on2(
            Limits::default(),
            |_, _, _, _, _| {},
            Some(crate::engine::device::Worker::WebGpu(worker)),
            #[cfg(all(unix, target_endian = "little"))]
            None,
        )
        .map(|(text, _)| text)
        .map_err(|trap| trap.error)
    }
    pub(super) fn execute_on2(
        &self,
        limits: Limits,
        mut trace: impl FnMut(usize, usize, usize, Span, &[Value<'_>]),
        worker: Option<crate::engine::device::Worker<'_>>,
        #[cfg(all(unix, target_endian = "little"))] mut chain: Option<&mut cuda::Chain>,
    ) -> Result<(String, Statistics), Trap> {
        let m = &self.0;
        let max_depth = crate::engine::host::active_max_depth();
        let mut frames = vec![Frame::new(m.entry, 0, 0, Vec::new())];
        let mut output = String::new();
        let mut stats = Statistics::default();
        let mut fuel = Fuel(crate::engine::host::active_max_steps().saturating_sub(1));
        let result = (|| -> Result<(), Error> {
            loop {
                stats.peak_frames = stats.peak_frames.max(frames.len());
                let Some(f) = frames.last_mut() else { break };
                let i = {
                    let func = m
                        .functions
                        .get(f.id)
                        .ok_or_else(|| invalid("invalid function frame"))?;
                    let block = func
                        .blocks
                        .get(f.block)
                        .ok_or_else(|| invalid("invalid function block"))?;
                    block
                        .get(f.pc)
                        .cloned()
                        .ok_or_else(|| invalid("invalid instruction pointer"))?
                };
                let span = &i.span;
                f.pc =
                    f.pc.checked_add(1)
                        .ok_or_else(|| invalid("instruction pointer overflow"))?;
                let live = f.suspended
                    + f.locals.len()
                    + f.stack.len()
                    + usize::from(f.iteration.is_some())
                    + f.for_iterations.len();
                let needed = match i.op {
                    Op::Builtin(_, 0) | Op::Const(_) | Op::EnterConst(..) | Op::Local(_) => {
                        live + 1
                    }
                    Op::UnitReturn if f.depth != 0 => f.suspended + 1,
                    Op::ForEnter(..) | Op::ForNext(..) => live + 1,
                    _ => live,
                };
                if needed > limits.live_values {
                    return Err(error(span, "E_LIMIT", "VM live value limit exceeded"));
                }
                stats.peak_values = stats.peak_values.max(live);
                if stats.instructions >= limits.instructions {
                    return Err(error(span, "E_LIMIT", "VM instruction budget exceeded"));
                }
                stats.instructions += 1;
                trace(f.id, f.block, f.pc - 1, *span, &f.locals);
                #[cfg(all(unix, target_endian = "little"))]
                if let Some(cuda) = chain.as_deref_mut() {
                    if cuda
                        .step(i.op, &mut f.stack, &mut fuel, &mut stats, limits, span)
                        .map_err(|mut e| {
                            if e.code == "E_CUDA" {
                                e.span = *span;
                            }
                            e
                        })?
                    {
                        continue;
                    }
                }
                if let Op::Enter(d) | Op::EnterConst(d, _) = i.op {
                    if f.depth + 1 + d > max_depth {
                        return Err(error(span, "E_LIMIT", "evaluation depth exceeded"));
                    }
                    fuel.tick(1, span)?;
                }
                use Op::*;
                match i.op {
                    Statement => fuel.tick(1, span)?,
                    Enter(_) => {}
                    Const(k) | EnterConst(_, k) => f.stack.push(constant(
                        m.constants
                            .get(k)
                            .ok_or_else(|| invalid("invalid constant index"))?,
                    )),
                    Local(k) => {
                        if f.moved.get(k).copied().unwrap_or(false) {
                            return Err(error(span, "E_MOVE", "a moved binding cannot be read"));
                        }
                        let v = f
                            .locals
                            .get_mut(k)
                            .ok_or_else(|| invalid("invalid local slot"))?;
                        if let Value::Tensor { data, .. } = v {
                            charge_tensor(&mut stats, data.len(), limits, span)?;
                        }
                        if let Value::Dyn(t) = v {
                            charge_tensor(&mut stats, t.elements(), limits, span)?;
                        }
                        #[cfg(all(unix, target_endian = "little"))]
                        if chain.is_some() {
                            if let Value::Cuda(buf, _) = v {
                                charge_tensor(&mut stats, buf.len(), limits, span)?;
                            }
                            f.stack.push(cuda::Chain::read(v, &mut fuel, span)?);
                            continue;
                        }
                        f.stack.push(values::read(v, &mut fuel, span)?);
                    }
                    Take(k) => {
                        if f.moved.get(k).copied().unwrap_or(false) {
                            return Err(error(
                                span,
                                "E_MOVE",
                                "a moved binding cannot be moved again",
                            ));
                        }
                        let value = f
                            .locals
                            .get_mut(k)
                            .ok_or_else(|| invalid("invalid local slot"))?;
                        let movable = match value {
                            Value::Str(_) | Value::Tensor { .. } | Value::Dyn(_) => true,
                            #[cfg(all(unix, target_endian = "little"))]
                            Value::Cuda(..) => true,
                            _ => false,
                        };
                        if !movable {
                            return Err(error(
                                span,
                                "E_MOVE",
                                "move supports only string and tensor values",
                            ));
                        }
                        if f.moved.len() <= k {
                            f.moved.resize(k + 1, false);
                        }
                        f.moved[k] = true;
                        f.stack.push(std::mem::replace(value, Value::Unit));
                    }
                    Each(id) => {
                        let v = f.pop()?;
                        let (data, index) = match (f.iteration.take(), v) {
                            (Option::None, Value::Seq(data)) => (data, 0),
                            (Some(state), Value::Unit) => state,
                            _ => return Err(invalid("invalid iteration continuation")),
                        };
                        if let Some(&x) = data.get(index) {
                            let depth = f.depth + 1;
                            if depth >= max_depth {
                                return Err(error(span, "E_LIMIT", "call depth exceeded"));
                            }
                            fuel.tick(1, span)?;
                            let suspended = f.suspended + f.locals.len() + 1;
                            if suspended + 1 > limits.live_values {
                                return Err(error(span, "E_LIMIT", "VM live value limit exceeded"));
                            }
                            f.iteration = Some((data, index + 1));
                            f.pc -= 1;
                            frames.push(Frame::new(id, depth, suspended, vec![Value::Int(x)]));
                        }
                    }
                    TryBind | TryBindAt(_) => match values::propagate(f.pop()?)? {
                        std::ops::ControlFlow::Continue(v) => {
                            let slot = match i.op {
                                TryBindAt(slot) => slot,
                                TryBind => f.locals.len(),
                                _ => return Err(invalid("invalid propagation opcode")),
                            };
                            let end = local_end(slot, limits)?;
                            if f.locals.len() < end {
                                f.locals.resize(end, Value::Unit);
                                f.moved.resize(end, false);
                            }
                            f.locals[slot] = v;
                            f.moved[slot] = false;
                        }
                        std::ops::ControlFlow::Break(v) => {
                            frames.pop();
                            if let Some(p) = frames.last_mut() {
                                p.stack.push(v);
                            }
                        }
                    },
                    Bind | BindAt(_) | AssignAt(_) => {
                        let v = f.pop()?;
                        let slot = match i.op {
                            BindAt(slot) | AssignAt(slot) => slot,
                            Bind => f.locals.len(),
                            _ => return Err(invalid("invalid binding opcode")),
                        };
                        let end = local_end(slot, limits)?;
                        if f.locals.len() < end {
                            f.locals.resize(end, Value::Unit);
                            f.moved.resize(end, false);
                        }
                        f.locals[slot] = v;
                        f.moved[slot] = false;
                    }
                    Drop => {
                        f.pop()?;
                    }
                    Print => f.pop()?.print_line(&mut output, span)?,
                    Neg | I64 | F64 | U8 | U16 | U32 | U64 | F16 | F32 | BF16 | I8 | I16 | I32
                    | F8E4M3 | I4 | Trit => {
                        let v = f.pop()?;
                        let x = match i.op {
                            I64 => values::cast(&Type::I64, v, span)?,
                            F64 => values::cast(&Type::F64, v, span)?,
                            U8 => values::cast(&Type::U8, v, span)?,
                            U16 => values::cast(&Type::U16, v, span)?,
                            U32 => values::cast(&Type::U32, v, span)?,
                            U64 => values::cast(&Type::U64, v, span)?,
                            F16 => values::cast(&Type::F16, v, span)?,
                            F32 => values::cast(&Type::F32, v, span)?,
                            BF16 => values::cast(&Type::BF16, v, span)?,
                            I8 => values::cast(&Type::I8, v, span)?,
                            I16 => values::cast(&Type::I16, v, span)?,
                            I32 => values::cast(&Type::I32, v, span)?,
                            F8E4M3 => values::cast(&Type::F8E4M3, v, span)?,
                            I4 => values::cast(&Type::I4, v, span)?,
                            Trit => values::cast(&Type::Trit, v, span)?,
                            _ => values::negate(v, span)?,
                        };
                        f.stack.push(x);
                    }
                    Add | Sub | Mul | Div | Matmul => {
                        let b = f.pop()?;
                        let a = f.pop()?;
                        if let (Value::Tensor { rows, cols, .. }, Value::Tensor { cols: n, .. }) =
                            (&a, &b)
                        {
                            charge_tensor(
                                &mut stats,
                                area(*rows, if i.op == Matmul { *n } else { *cols }, span)?,
                                limits,
                                span,
                            )?;
                        }
                        if let (Value::Dyn(a), Value::Dyn(b)) = (&a, &b) {
                            // Runtime matmul shape errors surface in binary_on;
                            // charge the elementwise/output bound that fits.
                            let bound = if i.op == Matmul && a.rank() == 2 && b.rank() == 2 {
                                area(a.shape()[0], b.shape()[1], span)?
                            } else {
                                a.elements()
                            };
                            charge_tensor(&mut stats, bound, limits, span)?;
                        }
                        f.stack.push(values::binary_on(
                            i.op.symbol().ok_or_else(|| invalid("invalid arithmetic"))?,
                            a,
                            b,
                            &mut fuel,
                            span,
                            worker,
                        )?);
                    }
                    Data(id, _, arity) => {
                        let op = crate::frontend::DataOp::decode(id)
                            .ok_or_else(|| invalid("unknown data operation"))?;
                        let start = f
                            .stack
                            .len()
                            .checked_sub(arity)
                            .ok_or_else(|| invalid("invalid nominal arity"))?;
                        let values = f.stack.split_off(start);
                        f.stack.push(values::data(op, values, &mut fuel, span)?);
                    }
                    Builtin(id, n) => {
                        let start = f
                            .stack
                            .len()
                            .checked_sub(n)
                            .ok_or_else(|| invalid("invalid builtin arity"))?;
                        let op = crate::frontend::Builtin::from_id(id)
                            .ok_or_else(|| invalid("unknown builtin"))?;
                        if let Some(res) = try_cow_builtin(
                            op,
                            start,
                            m.functions
                                .get(f.id)
                                .and_then(|func| func.blocks.get(f.block))
                                .and_then(|blk| blk.get(f.pc))
                                .and_then(|ins| match ins.op {
                                    AssignAt(slot) => Some(slot),
                                    _ => None,
                                }),
                            &mut f.stack,
                            &mut f.locals,
                            &f.moved,
                            &mut fuel,
                            span,
                        ) {
                            f.stack.push(res?);
                            continue;
                        }
                        let args: &[Value<'_>] = f.stack.as_slice().split_at(start).1;
                        use crate::frontend::Builtin::{AdFill, Dyn, Reshape, Set, Transpose};
                        if let (Transpose, [Value::Tensor { data, .. }]) = (op, args) {
                            charge_tensor(&mut stats, data.len(), limits, span)?;
                        }
                        // Charge the output the operation actually allocates,
                        // not its inputs (inputs are already owned values).
                        // Views/transposes share the base buffer and charge
                        // 0; Set/AdFill/Dyn materialize a dense copy.
                        let out_cells = |v: &Value<'_>| match v {
                            Value::Dyn(t) => t.elements(),
                            Value::Tensor { data, .. } => data.len(),
                            _ => 0,
                        };
                        match (op, args) {
                            (Set | AdFill, [v, ..]) => {
                                charge_tensor(&mut stats, out_cells(v), limits, span)?
                            }
                            (Dyn, [v]) => charge_tensor(&mut stats, out_cells(v), limits, span)?,
                            (Reshape, [Value::Dyn(t), ..]) if !t.is_contiguous() => {
                                charge_tensor(&mut stats, t.elements(), limits, span)?
                            }
                            _ => {}
                        }
                        let value = match crate::engine::builtins::apply_on(
                            op, args, &mut fuel, span, worker,
                        ) {
                            Err(e) if e.code == "E_EXIT" => return Ok(()),
                            result => result?,
                        };
                        f.stack.truncate(start);
                        f.stack.push(value);
                    }
                    Tensor(rows, cols) => {
                        let n = area(rows, cols, span)?;
                        charge_tensor(&mut stats, n, limits, span)?;
                        let mut data = allocate(n, span)?;
                        for cell in data.iter_mut().rev() {
                            if let Value::Float(x) = f.pop()? {
                                *cell = x;
                            } else {
                                return Err(invalid("invalid tensor cell"));
                            }
                        }
                        f.stack.push(Value::Tensor { rows, cols, data });
                    }
                    Call(id, d) | Case(id, _, d) => {
                        let id = if let Case(_, second, _) = i.op {
                            let v = f.pop()?;
                            let (arm, payload) = values::select(v, &mut fuel, span)?;
                            f.stack.push(payload);
                            if arm == 0 {
                                id
                            } else {
                                second
                            }
                        } else {
                            id
                        };
                        let depth = f.depth + 2 + d;
                        if depth >= max_depth {
                            return Err(error(span, "E_LIMIT", "call depth exceeded"));
                        }
                        fuel.tick(1, span)?;
                        let argc = m
                            .functions
                            .get(id)
                            .ok_or_else(|| invalid("invalid call target"))?
                            .params
                            .len();
                        let start = f
                            .stack
                            .len()
                            .checked_sub(argc)
                            .ok_or_else(|| invalid("call operand stack underflow"))?;
                        let args = f.stack.split_off(start);
                        frames.push(Frame::new(id, depth, live.saturating_sub(argc), args));
                    }
                    Eq | Lt | Le | Gt | Ge | Ne
                        if matches!(
                            (
                                &f.stack[f.stack.len().saturating_sub(2)],
                                &f.stack[f.stack.len().saturating_sub(1)]
                            ),
                            (Value::I8(_), Value::I8(_))
                                | (Value::I16(_), Value::I16(_))
                                | (Value::I32(_), Value::I32(_))
                                | (Value::U8(_), Value::U8(_))
                                | (Value::U16(_), Value::U16(_))
                                | (Value::U32(_), Value::U32(_))
                                | (Value::U64(_), Value::U64(_))
                                | (Value::F16(_), Value::F16(_))
                                | (Value::F32(_), Value::F32(_))
                                | (Value::BF16(_), Value::BF16(_))
                        ) =>
                    {
                        let b = f.pop()?;
                        let a = f.pop()?;
                        let op = match i.op {
                            Eq => '=',
                            Ne => 'n',
                            Lt => '<',
                            Le => 'l',
                            Gt => '>',
                            _ => 'g',
                        };
                        f.stack.push(values::binary(op, a, b, &mut fuel, span)?);
                    }
                    Eq | Lt | Le | Gt | Ge | Ne => {
                        let b = f.pop()?;
                        let a = f.pop()?;
                        let op = match i.op {
                            Eq => '=',
                            Ne => 'n',
                            Lt => '<',
                            Le => 'l',
                            Gt => '>',
                            _ => 'g',
                        };
                        f.stack.push(values::binary(op, a, b, &mut fuel, span)?);
                    }
                    And | Or => {
                        let b = f.pop()?;
                        let a = f.pop()?;
                        match (a, b) {
                            (Value::Bool(x), Value::Bool(y)) => f
                                .stack
                                .push(Value::Bool(if i.op == And { x && y } else { x || y })),
                            _ => return Err(invalid("invalid boolean operands")),
                        }
                    }
                    Not => {
                        if let Value::Bool(x) = f.pop()? {
                            f.stack.push(Value::Bool(!x));
                        } else {
                            return Err(invalid("invalid boolean operand"));
                        }
                    }
                    Jump(b) => f.jump(b),
                    Branch(y, n) => {
                        if let Value::Bool(x) = f.pop()? {
                            f.jump(if x { y } else { n });
                        } else {
                            return Err(invalid("invalid branch condition"));
                        }
                    }
                    ForEnter(binder, body, exit) => {
                        let seq = f.pop()?;
                        let data = match seq {
                            Value::Seq(data) => data,
                            _ => return Err(invalid("ForEnter expects a sequence")),
                        };
                        if let Some(&x) = data.first() {
                            let end = local_end(binder, limits)?;
                            if f.locals.len() < end {
                                f.locals.resize(end, Value::Unit);
                                f.moved.resize(end, false);
                            }
                            f.locals[binder] = Value::Int(x);
                            f.moved[binder] = false;
                            f.for_iterations.push((data, 1));
                            f.jump(body);
                        } else {
                            f.jump(exit);
                        }
                    }
                    ForNext(binder, body, exit) => {
                        let Some((data, index)) = f.for_iterations.last_mut() else {
                            return Err(invalid("ForNext without active iteration"));
                        };
                        if let Some(&x) = data.get(*index) {
                            let end = local_end(binder, limits)?;
                            if f.locals.len() < end {
                                f.locals.resize(end, Value::Unit);
                                f.moved.resize(end, false);
                            }
                            f.locals[binder] = Value::Int(x);
                            f.moved[binder] = false;
                            *index = index
                                .checked_add(1)
                                .ok_or_else(|| invalid("iteration index overflow"))?;
                            f.jump(body);
                        } else {
                            f.for_iterations.pop();
                            f.jump(exit);
                        }
                    }
                    ClearIter => {
                        f.for_iterations
                            .pop()
                            .ok_or_else(|| invalid("break without active iteration"))?;
                    }
                    Unreachable => {
                        return Err(invalid("reached unreachable instruction"));
                    }
                    Return | UnitReturn => {
                        let v = if i.op == Return {
                            f.pop()?
                        } else {
                            Value::Unit
                        };
                        frames.pop();
                        if let Some(parent) = frames.last_mut() {
                            parent.stack.push(v);
                        }
                    }
                }
            }
            Ok(())
        })();
        result.map_err(|error| Trap {
            error,
            frames: frames
                .iter()
                .rev()
                .map(|f| (f.id, f.block, f.pc.saturating_sub(1)))
                .collect(),
        })?;
        Ok((output, stats))
    }
}
