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
        self.execute_fast(limits, self.0.entry, Vec::new())
    }
    /// Execute bytecode with a cooperative cancellation / deadline token.
    pub fn execute_with_cancel(
        &self,
        limits: Limits,
        cancel: &crate::engine::values::CancelToken,
    ) -> Result<(String, Statistics), Trap> {
        crate::engine::values::with_cancel(cancel, || self.execute(limits))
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

    fn execute_fast(
        &self,
        limits: Limits,
        entry_fn: usize,
        entry_args: Vec<Value<'_>>,
    ) -> Result<(String, Statistics), Trap> {
        #[derive(Clone, Copy)]
        struct FastFrame {
            id: usize,
            block: usize,
            pc: usize,
            depth: usize,
            locals_base: usize,
            locals_len: usize,
            locals_used: usize,
            stack_base: usize,
            for_base: usize,
            each_slot: usize,
            suspended: usize,
        }

        let m = &self.0;
        let fn_locals: Vec<usize> = m
            .functions
            .iter()
            .map(|f| {
                let mut n = f.params.len();
                for blk in &f.blocks {
                    for ins in blk {
                        match ins.op {
                            Op::Local(s)
                            | Op::Take(s)
                            | Op::BindAt(s)
                            | Op::AssignAt(s)
                            | Op::TryBindAt(s)
                            | Op::ForEnter(s, ..)
                            | Op::ForNext(s, ..) => n = n.max(s + 1),
                            Op::Bind | Op::TryBind => n += 1,
                            _ => {}
                        }
                    }
                }
                n
            })
            .collect();

        let max_depth = crate::engine::host::active_max_depth();
        let entry_cap = *fn_locals.get(entry_fn).unwrap_or(&0);
        let mut locals_arena: Vec<Value<'_>> = Vec::with_capacity(entry_cap.max(256));
        let mut moved_arena: Vec<bool> = Vec::with_capacity(entry_cap.max(256));
        let mut val_stack: Vec<Value<'_>> = Vec::with_capacity(256);
        let mut for_iters: Vec<(Rc<Vec<i64>>, usize)> = Vec::new();
        let mut each_iters: Vec<Option<(Rc<Vec<i64>>, usize)>> = Vec::new();
        let mut frames: Vec<FastFrame> = Vec::with_capacity(64);
        let entry_argc = entry_args.len();
        locals_arena.extend(entry_args);
        if entry_cap > entry_argc {
            locals_arena.resize(entry_cap, Value::Unit);
        }
        moved_arena.resize(entry_cap, false);
        frames.push(FastFrame {
            id: entry_fn,
            block: 0,
            pc: 0,
            depth: 0,
            locals_base: 0,
            locals_len: entry_cap,
            locals_used: entry_argc,
            stack_base: 0,
            for_base: 0,
            each_slot: usize::MAX,
            suspended: 0,
        });

        let mut output = String::new();
        let mut stats = Statistics::default();
        let mut fuel = Fuel(crate::engine::host::active_max_steps().saturating_sub(1));
        let mut trap_frame_snapshot: Vec<(usize, usize, usize)> = Vec::new();
        let result: Result<(), Error> = std::thread::scope(|scope| {
            let mut spawned: Vec<std::thread::ScopedJoinHandle<'_, Result<String, Error>>> =
                Vec::new();
            let run_res = (|| -> Result<(), Error> {
                let mut cur_id = entry_fn;
                let mut cur_blk = m
                    .functions
                    .get(cur_id)
                    .and_then(|f| f.blocks.first())
                    .ok_or_else(|| invalid("invalid entry block"))?
                    .as_slice();
                let mut fi = 0usize;
                stats.peak_frames = 1;
                loop {
                    let pc = frames[fi].pc;
                    let ins = cur_blk
                        .get(pc)
                        .ok_or_else(|| invalid("invalid instruction pointer"))?;
                    let span = &ins.span;
                    frames[fi].pc = pc + 1;

                    let live = frames[fi].suspended
                        + frames[fi].locals_used
                        + (val_stack.len() - frames[fi].stack_base)
                        + usize::from(frames[fi].each_slot != usize::MAX)
                        + (for_iters.len() - frames[fi].for_base);
                    if stats.instructions >= limits.instructions {
                        return Err(error(span, "E_LIMIT", "VM instruction budget exceeded"));
                    }
                    stats.instructions += 1;
                    if live > stats.peak_values {
                        stats.peak_values = live;
                    }
                    let op = ins.op;
                    use Op::*;
                    match op {
                        Local(k) => {
                            if live + 1 > limits.live_values {
                                return Err(error(span, "E_LIMIT", "VM live value limit exceeded"));
                            }
                            if k >= frames[fi].locals_used {
                                return Err(invalid("invalid local slot"));
                            }
                            let idx = frames[fi].locals_base + k;
                            if moved_arena[idx] {
                                return Err(error(
                                    span,
                                    "E_MOVE",
                                    "a moved binding cannot be read",
                                ));
                            }
                            let v = match &locals_arena[idx] {
                                Value::Int(x) => Value::Int(*x),
                                Value::Float(x) => Value::Float(*x),
                                Value::Bool(x) => Value::Bool(*x),
                                Value::I8(x) => Value::I8(*x),
                                Value::I16(x) => Value::I16(*x),
                                Value::I32(x) => Value::I32(*x),
                                Value::U8(x) => Value::U8(*x),
                                Value::U16(x) => Value::U16(*x),
                                Value::U32(x) => Value::U32(*x),
                                Value::U64(x) => Value::U64(*x),
                                Value::F32(x) => Value::F32(*x),
                                Value::F16(x) => Value::F16(*x),
                                Value::BF16(x) => Value::BF16(*x),
                                Value::F8E4M3(x) => Value::F8E4M3(*x),
                                Value::I4(x) => Value::I4(*x),
                                Value::Trit(x) => Value::Trit(*x),
                                Value::Unit => Value::Unit,
                                Value::Allocator(x) => Value::Allocator(*x),
                                Value::Channel(arc) => {
                                    fuel.tick(1, span)?;
                                    Value::Channel(std::sync::Arc::clone(arc))
                                }
                                _ => {
                                    let slot = &mut locals_arena[idx];
                                    if let Value::Tensor { data, .. } = slot {
                                        charge_tensor(&mut stats, data.len(), limits, span)?;
                                    }
                                    if let Value::Dyn(t) = slot {
                                        charge_tensor(&mut stats, t.elements(), limits, span)?;
                                    }
                                    values::read(slot, &mut fuel, span)?
                                }
                            };
                            val_stack.push(v);
                        }
                        Const(k) => {
                            if live + 1 > limits.live_values {
                                return Err(error(span, "E_LIMIT", "VM live value limit exceeded"));
                            }
                            let c = m
                                .constants
                                .get(k)
                                .ok_or_else(|| invalid("invalid constant index"))?;
                            val_stack.push(constant(c));
                        }
                        EnterConst(d, k) => {
                            if frames[fi].depth + 1 + d > max_depth {
                                return Err(error(span, "E_LIMIT", "evaluation depth exceeded"));
                            }
                            fuel.tick(1, span)?;
                            if live + 1 > limits.live_values {
                                return Err(error(span, "E_LIMIT", "VM live value limit exceeded"));
                            }
                            let c = m
                                .constants
                                .get(k)
                                .ok_or_else(|| invalid("invalid constant index"))?;
                            val_stack.push(constant(c));
                        }
                        Enter(d) => {
                            if frames[fi].depth + 1 + d > max_depth {
                                return Err(error(span, "E_LIMIT", "evaluation depth exceeded"));
                            }
                            fuel.tick(1, span)?;
                        }
                        Statement => fuel.tick(1, span)?,
                        Add => {
                            let b = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            let a = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            match (a, b) {
                                (Value::Int(x), Value::Int(y)) => {
                                    fuel.tick(1, span)?;
                                    let z = x.checked_add(y).ok_or_else(|| {
                                        error(span, "E_OVERFLOW", "integer arithmetic overflow")
                                    })?;
                                    val_stack.push(Value::Int(z));
                                }
                                (Value::Float(x), Value::Float(y)) => {
                                    fuel.tick(1, span)?;
                                    let z = x + y;
                                    if !z.is_finite() {
                                        return Err(error(
                                            span,
                                            "E_ARITH",
                                            "nonfinite floating-point result",
                                        ));
                                    }
                                    val_stack.push(Value::Float(z));
                                }
                                (a, b) => {
                                    if let (
                                        Value::Tensor { rows, cols, .. },
                                        Value::Tensor { .. },
                                    ) = (&a, &b)
                                    {
                                        charge_tensor(
                                            &mut stats,
                                            area(*rows, *cols, span)?,
                                            limits,
                                            span,
                                        )?;
                                    }
                                    if let (Value::Dyn(da), Value::Dyn(_)) = (&a, &b) {
                                        charge_tensor(&mut stats, da.elements(), limits, span)?;
                                    }
                                    val_stack.push(values::binary('+', a, b, &mut fuel, span)?);
                                }
                            }
                        }
                        Sub => {
                            let b = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            let a = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            match (a, b) {
                                (Value::Int(x), Value::Int(y)) => {
                                    fuel.tick(1, span)?;
                                    let z = x.checked_sub(y).ok_or_else(|| {
                                        error(span, "E_OVERFLOW", "integer arithmetic overflow")
                                    })?;
                                    val_stack.push(Value::Int(z));
                                }
                                (Value::Float(x), Value::Float(y)) => {
                                    fuel.tick(1, span)?;
                                    let z = x - y;
                                    if !z.is_finite() {
                                        return Err(error(
                                            span,
                                            "E_ARITH",
                                            "nonfinite floating-point result",
                                        ));
                                    }
                                    val_stack.push(Value::Float(z));
                                }
                                (a, b) => {
                                    if let (
                                        Value::Tensor { rows, cols, .. },
                                        Value::Tensor { .. },
                                    ) = (&a, &b)
                                    {
                                        charge_tensor(
                                            &mut stats,
                                            area(*rows, *cols, span)?,
                                            limits,
                                            span,
                                        )?;
                                    }
                                    if let (Value::Dyn(da), Value::Dyn(_)) = (&a, &b) {
                                        charge_tensor(&mut stats, da.elements(), limits, span)?;
                                    }
                                    val_stack.push(values::binary('-', a, b, &mut fuel, span)?);
                                }
                            }
                        }
                        Mul => {
                            let b = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            let a = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            match (a, b) {
                                (Value::Int(x), Value::Int(y)) => {
                                    fuel.tick(1, span)?;
                                    let z = x.checked_mul(y).ok_or_else(|| {
                                        error(span, "E_OVERFLOW", "integer arithmetic overflow")
                                    })?;
                                    val_stack.push(Value::Int(z));
                                }
                                (Value::Float(x), Value::Float(y)) => {
                                    fuel.tick(1, span)?;
                                    let z = x * y;
                                    if !z.is_finite() {
                                        return Err(error(
                                            span,
                                            "E_ARITH",
                                            "nonfinite floating-point result",
                                        ));
                                    }
                                    val_stack.push(Value::Float(z));
                                }
                                (a, b) => {
                                    if let (
                                        Value::Tensor { rows, cols, .. },
                                        Value::Tensor { .. },
                                    ) = (&a, &b)
                                    {
                                        charge_tensor(
                                            &mut stats,
                                            area(*rows, *cols, span)?,
                                            limits,
                                            span,
                                        )?;
                                    }
                                    if let (Value::Dyn(da), Value::Dyn(_)) = (&a, &b) {
                                        charge_tensor(&mut stats, da.elements(), limits, span)?;
                                    }
                                    val_stack.push(values::binary('*', a, b, &mut fuel, span)?);
                                }
                            }
                        }
                        Div | Matmul => {
                            let b = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            let a = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            if let (
                                Value::Tensor { rows, cols, .. },
                                Value::Tensor { cols: n, .. },
                            ) = (&a, &b)
                            {
                                charge_tensor(
                                    &mut stats,
                                    area(*rows, if op == Matmul { *n } else { *cols }, span)?,
                                    limits,
                                    span,
                                )?;
                            }
                            if let (Value::Dyn(da), Value::Dyn(db)) = (&a, &b) {
                                let bound = if op == Matmul && da.rank() == 2 && db.rank() == 2 {
                                    area(da.shape()[0], db.shape()[1], span)?
                                } else {
                                    da.elements()
                                };
                                charge_tensor(&mut stats, bound, limits, span)?;
                            }
                            val_stack.push(values::binary(
                                if op == Div { '/' } else { '@' },
                                a,
                                b,
                                &mut fuel,
                                span,
                            )?);
                        }
                        Le | Lt | Gt | Ge | Eq | Ne => {
                            let b = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            let a = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            match (a, b) {
                                (Value::Int(x), Value::Int(y)) => {
                                    fuel.tick(1, span)?;
                                    let res = match op {
                                        Le => x <= y,
                                        Lt => x < y,
                                        Gt => x > y,
                                        Ge => x >= y,
                                        Eq => x == y,
                                        _ => x != y,
                                    };
                                    val_stack.push(Value::Bool(res));
                                }
                                (a, b) => {
                                    let sym = match op {
                                        Eq => '=',
                                        Ne => 'n',
                                        Lt => '<',
                                        Le => 'l',
                                        Gt => '>',
                                        _ => 'g',
                                    };
                                    val_stack.push(values::binary(sym, a, b, &mut fuel, span)?);
                                }
                            }
                        }
                        And | Or => {
                            let b = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            let a = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            match (a, b) {
                                (Value::Bool(x), Value::Bool(y)) => {
                                    val_stack.push(Value::Bool(if op == And {
                                        x && y
                                    } else {
                                        x || y
                                    }));
                                }
                                _ => return Err(invalid("invalid boolean operands")),
                            }
                        }
                        Not => {
                            if let Some(Value::Bool(x)) = val_stack.pop() {
                                val_stack.push(Value::Bool(!x));
                            } else {
                                return Err(invalid("invalid boolean operand"));
                            }
                        }
                        Jump(target) => {
                            frames[fi].block = target;
                            frames[fi].pc = 0;
                            cur_blk = m.functions[cur_id]
                                .blocks
                                .get(target)
                                .ok_or_else(|| invalid("invalid block"))?
                                .as_slice();
                        }
                        Branch(yes, no) => {
                            let cond = match val_stack.pop() {
                                Some(Value::Bool(b)) => b,
                                _ => return Err(invalid("invalid branch condition")),
                            };
                            let target = if cond { yes } else { no };
                            frames[fi].block = target;
                            frames[fi].pc = 0;
                            cur_blk = m.functions[cur_id]
                                .blocks
                                .get(target)
                                .ok_or_else(|| invalid("invalid block"))?
                                .as_slice();
                        }
                        Call(id, d) => {
                            let depth = frames[fi].depth + 2 + d;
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
                            let start = val_stack
                                .len()
                                .checked_sub(argc)
                                .ok_or_else(|| invalid("call operand stack underflow"))?;
                            let callee_cap = fn_locals[id];
                            let new_base = locals_arena.len();
                            locals_arena.extend(val_stack.drain(start..));
                            if callee_cap > argc {
                                locals_arena.resize(new_base + callee_cap, Value::Unit);
                            }
                            moved_arena.resize(new_base + callee_cap, false);
                            frames.push(FastFrame {
                                id,
                                block: 0,
                                pc: 0,
                                depth,
                                locals_base: new_base,
                                locals_len: callee_cap,
                                locals_used: argc,
                                stack_base: val_stack.len(),
                                for_base: for_iters.len(),
                                each_slot: usize::MAX,
                                suspended: live.saturating_sub(argc),
                            });
                            fi += 1;
                            if frames.len() > stats.peak_frames {
                                stats.peak_frames = frames.len();
                            }
                            cur_id = id;
                            cur_blk = m.functions[id].blocks[0].as_slice();
                        }
                        Case(first, second, d) => {
                            let v = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            let (arm, payload) = values::select(v, &mut fuel, span)?;
                            let id = if arm == 0 { first } else { second };
                            let depth = frames[fi].depth + 2 + d;
                            if depth >= max_depth {
                                return Err(error(span, "E_LIMIT", "call depth exceeded"));
                            }
                            fuel.tick(1, span)?;
                            let callee_cap = fn_locals[id].max(1);
                            let new_base = locals_arena.len();
                            locals_arena.push(payload);
                            if callee_cap > 1 {
                                locals_arena.resize(new_base + callee_cap, Value::Unit);
                            }
                            moved_arena.resize(new_base + callee_cap, false);
                            frames.push(FastFrame {
                                id,
                                block: 0,
                                pc: 0,
                                depth,
                                locals_base: new_base,
                                locals_len: callee_cap,
                                locals_used: 1,
                                stack_base: val_stack.len(),
                                for_base: for_iters.len(),
                                each_slot: usize::MAX,
                                suspended: live.saturating_sub(1),
                            });
                            fi += 1;
                            if frames.len() > stats.peak_frames {
                                stats.peak_frames = frames.len();
                            }
                            cur_id = id;
                            cur_blk = m.functions[id].blocks[0].as_slice();
                        }
                        Spawn(id, d) => {
                            let depth = frames[fi].depth + 2 + d;
                            if depth >= max_depth {
                                return Err(error(span, "E_LIMIT", "call depth exceeded"));
                            }
                            fuel.tick(1, span)?;
                            let argc = m
                                .functions
                                .get(id)
                                .ok_or_else(|| invalid("invalid spawn target"))?
                                .params
                                .len();
                            let start = val_stack
                                .len()
                                .checked_sub(argc)
                                .ok_or_else(|| invalid("spawn operand stack underflow"))?;
                            let mut owned_args = Vec::with_capacity(argc);
                            for v in val_stack.drain(start..) {
                                owned_args.push(v.to_owned_send(span)?);
                            }
                            let parent_cancel = values::current_cancel_token();
                            let handle = scope.spawn(move || {
                                let args = owned_args
                                    .into_iter()
                                    .map(values::OwnedValue::into_value)
                                    .collect();
                                let run_fn = || {
                                    self.execute_fast(limits, id, args)
                                        .map(|(s, _)| s)
                                        .map_err(|t| t.error)
                                };
                                if let Some(tok) = parent_cancel {
                                    values::with_cancel(&tok, run_fn)
                                } else {
                                    run_fn()
                                }
                            });
                            spawned.push(handle);
                        }
                        Return | UnitReturn => {
                            if op == UnitReturn
                                && frames[fi].depth != 0
                                && frames[fi].suspended + 1 > limits.live_values
                            {
                                return Err(error(span, "E_LIMIT", "VM live value limit exceeded"));
                            }
                            let ret_val = if op == Return {
                                val_stack.pop().ok_or_else(|| invalid("stack underflow"))?
                            } else {
                                Value::Unit
                            };
                            let popped = frames.pop().ok_or_else(|| invalid("frame underflow"))?;
                            locals_arena.truncate(popped.locals_base);
                            moved_arena.truncate(popped.locals_base);
                            val_stack.truncate(popped.stack_base);
                            for_iters.truncate(popped.for_base);
                            if popped.each_slot != usize::MAX {
                                each_iters[popped.each_slot] = None;
                            }
                            if frames.is_empty() {
                                break;
                            }
                            fi -= 1;
                            val_stack.push(ret_val);
                            cur_id = frames[fi].id;
                            cur_blk = m.functions[cur_id].blocks[frames[fi].block].as_slice();
                        }
                        BindAt(slot) | AssignAt(slot) => {
                            let v = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            let end = local_end(slot, limits)?;
                            if frames[fi].locals_len < end {
                                return Err(invalid("local slot exceeds precomputed frame"));
                            }
                            let idx = frames[fi].locals_base + slot;
                            locals_arena[idx] = v;
                            moved_arena[idx] = false;
                            if end > frames[fi].locals_used {
                                frames[fi].locals_used = end;
                            }
                        }
                        TryBindAt(slot) => {
                            let v = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            match values::propagate(v)? {
                                std::ops::ControlFlow::Continue(inner) => {
                                    let end = local_end(slot, limits)?;
                                    if frames[fi].locals_len < end {
                                        return Err(invalid(
                                            "local slot exceeds precomputed frame",
                                        ));
                                    }
                                    let idx = frames[fi].locals_base + slot;
                                    locals_arena[idx] = inner;
                                    moved_arena[idx] = false;
                                    if end > frames[fi].locals_used {
                                        frames[fi].locals_used = end;
                                    }
                                }
                                std::ops::ControlFlow::Break(early) => {
                                    let popped =
                                        frames.pop().ok_or_else(|| invalid("frame underflow"))?;
                                    locals_arena.truncate(popped.locals_base);
                                    moved_arena.truncate(popped.locals_base);
                                    val_stack.truncate(popped.stack_base);
                                    for_iters.truncate(popped.for_base);
                                    if popped.each_slot != usize::MAX {
                                        each_iters[popped.each_slot] = None;
                                    }
                                    if frames.is_empty() {
                                        break;
                                    }
                                    fi -= 1;
                                    val_stack.push(early);
                                    cur_id = frames[fi].id;
                                    cur_blk =
                                        m.functions[cur_id].blocks[frames[fi].block].as_slice();
                                }
                            }
                        }
                        Bind | TryBind => {
                            let v = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            let val = if op == TryBind {
                                match values::propagate(v)? {
                                    std::ops::ControlFlow::Continue(inner) => inner,
                                    std::ops::ControlFlow::Break(early) => {
                                        let popped = frames
                                            .pop()
                                            .ok_or_else(|| invalid("frame underflow"))?;
                                        locals_arena.truncate(popped.locals_base);
                                        moved_arena.truncate(popped.locals_base);
                                        val_stack.truncate(popped.stack_base);
                                        for_iters.truncate(popped.for_base);
                                        if popped.each_slot != usize::MAX {
                                            each_iters[popped.each_slot] = None;
                                        }
                                        if frames.is_empty() {
                                            break;
                                        }
                                        fi -= 1;
                                        val_stack.push(early);
                                        cur_id = frames[fi].id;
                                        cur_blk =
                                            m.functions[cur_id].blocks[frames[fi].block].as_slice();
                                        continue;
                                    }
                                }
                            } else {
                                v
                            };
                            let slot = frames[fi].locals_used;
                            let end = local_end(slot, limits)?;
                            if end > frames[fi].locals_len {
                                return Err(invalid("implicit local exceeds precomputed frame"));
                            }
                            let idx = frames[fi].locals_base + slot;
                            locals_arena[idx] = val;
                            moved_arena[idx] = false;
                            frames[fi].locals_used = end;
                        }
                        Take(k) => {
                            if k >= frames[fi].locals_used {
                                return Err(invalid("invalid local slot"));
                            }
                            let idx = frames[fi].locals_base + k;
                            if moved_arena[idx] {
                                return Err(error(
                                    span,
                                    "E_MOVE",
                                    "a moved binding cannot be moved again",
                                ));
                            }
                            let movable = matches!(
                                locals_arena[idx],
                                Value::Str(_) | Value::Tensor { .. } | Value::Dyn(_)
                            );
                            if !movable {
                                return Err(error(
                                    span,
                                    "E_MOVE",
                                    "move supports only string and tensor values",
                                ));
                            }
                            moved_arena[idx] = true;
                            val_stack.push(std::mem::replace(&mut locals_arena[idx], Value::Unit));
                        }
                        Drop => {
                            val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                        }
                        Print => {
                            val_stack
                                .pop()
                                .ok_or_else(|| invalid("stack underflow"))?
                                .print_line(&mut output, span)?;
                        }
                        Neg | I64 | F64 | U8 | U16 | U32 | U64 | F16 | F32 | BF16 | I8 | I16
                        | I32 | F8E4M3 | I4 | Trit => {
                            let v = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            let x = match op {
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
                            val_stack.push(x);
                        }
                        Data(id, _, arity) => {
                            let dop = crate::frontend::DataOp::decode(id)
                                .ok_or_else(|| invalid("unknown data operation"))?;
                            let start = val_stack
                                .len()
                                .checked_sub(arity)
                                .ok_or_else(|| invalid("invalid nominal arity"))?;
                            let vals = val_stack.split_off(start);
                            val_stack.push(values::data(dop, vals, &mut fuel, span)?);
                        }
                        Builtin(id, n) => {
                            if n == 0 && live + 1 > limits.live_values {
                                return Err(error(span, "E_LIMIT", "VM live value limit exceeded"));
                            }
                            let start = val_stack
                                .len()
                                .checked_sub(n)
                                .ok_or_else(|| invalid("invalid builtin arity"))?;
                            let bop = crate::frontend::Builtin::from_id(id)
                                .ok_or_else(|| invalid("unknown builtin"))?;
                            let next_assign = cur_blk.get(pc + 1).and_then(|ins| match ins.op {
                                AssignAt(slot) => Some(slot),
                                _ => None,
                            });
                            let lb = frames[fi].locals_base;
                            let ll = frames[fi].locals_len;
                            if let Some(res) = try_cow_builtin(
                                bop,
                                start,
                                next_assign,
                                &mut val_stack,
                                &mut locals_arena[lb..lb + ll],
                                &moved_arena[lb..lb + ll],
                                &mut fuel,
                                span,
                            ) {
                                val_stack.push(res?);
                                continue;
                            }
                            let args = &val_stack[start..];
                            use crate::frontend::Builtin::{AdFill, Dyn, Reshape, Set, Transpose};
                            if let (Transpose, [Value::Tensor { data, .. }]) = (bop, args) {
                                charge_tensor(&mut stats, data.len(), limits, span)?;
                            }
                            let out_cells = |v: &Value<'_>| match v {
                                Value::Dyn(t) => t.elements(),
                                Value::Tensor { data, .. } => data.len(),
                                _ => 0,
                            };
                            match (bop, args) {
                                (Set | AdFill, [v, ..]) => {
                                    charge_tensor(&mut stats, out_cells(v), limits, span)?
                                }
                                (Dyn, [v]) => {
                                    charge_tensor(&mut stats, out_cells(v), limits, span)?
                                }
                                (Reshape, [Value::Dyn(t), ..]) if !t.is_contiguous() => {
                                    charge_tensor(&mut stats, t.elements(), limits, span)?
                                }
                                _ => {}
                            }
                            let value = match crate::engine::builtins::apply_on(
                                bop, args, &mut fuel, span, None,
                            ) {
                                Err(e) if e.code == "E_EXIT" => return Ok(()),
                                result => result?,
                            };
                            val_stack.truncate(start);
                            val_stack.push(value);
                        }
                        Tensor(rows, cols) => {
                            let n = area(rows, cols, span)?;
                            charge_tensor(&mut stats, n, limits, span)?;
                            let mut data = allocate(n, span)?;
                            for cell in data.iter_mut().rev() {
                                if let Some(Value::Float(x)) = val_stack.pop() {
                                    *cell = x;
                                } else {
                                    return Err(invalid("invalid tensor cell"));
                                }
                            }
                            val_stack.push(Value::Tensor { rows, cols, data });
                        }
                        Each(id) => {
                            let v = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            let es = frames[fi].each_slot;
                            let (data, index) = if es == usize::MAX {
                                match v {
                                    Value::Seq(d) => (d, 0),
                                    _ => return Err(invalid("invalid iteration continuation")),
                                }
                            } else {
                                each_iters[es]
                                    .take()
                                    .ok_or_else(|| invalid("invalid iteration continuation"))?
                            };
                            if let Some(&x) = data.get(index) {
                                let depth = frames[fi].depth + 1;
                                if depth >= max_depth {
                                    return Err(error(span, "E_LIMIT", "call depth exceeded"));
                                }
                                fuel.tick(1, span)?;
                                let suspended = frames[fi].suspended + frames[fi].locals_len + 1;
                                if suspended + 1 > limits.live_values {
                                    return Err(error(
                                        span,
                                        "E_LIMIT",
                                        "VM live value limit exceeded",
                                    ));
                                }
                                let slot = if es == usize::MAX {
                                    let s = each_iters.len();
                                    each_iters.push(Some((data, index + 1)));
                                    frames[fi].each_slot = s;
                                    s
                                } else {
                                    each_iters[es] = Some((data, index + 1));
                                    es
                                };
                                let _ = slot;
                                frames[fi].pc = pc;
                                let callee_cap = fn_locals[id].max(1);
                                let new_base = locals_arena.len();
                                locals_arena.push(Value::Int(x));
                                if callee_cap > 1 {
                                    locals_arena.resize(new_base + callee_cap, Value::Unit);
                                }
                                moved_arena.resize(new_base + callee_cap, false);
                                frames.push(FastFrame {
                                    id,
                                    block: 0,
                                    pc: 0,
                                    depth,
                                    locals_base: new_base,
                                    locals_len: callee_cap,
                                    locals_used: 1,
                                    stack_base: val_stack.len(),
                                    for_base: for_iters.len(),
                                    each_slot: usize::MAX,
                                    suspended,
                                });
                                fi += 1;
                                if frames.len() > stats.peak_frames {
                                    stats.peak_frames = frames.len();
                                }
                                cur_id = id;
                                cur_blk = m.functions[id].blocks[0].as_slice();
                            } else if es != usize::MAX {
                                frames[fi].each_slot = usize::MAX;
                            }
                        }
                        ForEnter(binder, body, exit) => {
                            if live + 1 > limits.live_values {
                                return Err(error(span, "E_LIMIT", "VM live value limit exceeded"));
                            }
                            let seq = val_stack.pop().ok_or_else(|| invalid("stack underflow"))?;
                            let data = match seq {
                                Value::Seq(data) => data,
                                _ => return Err(invalid("ForEnter expects a sequence")),
                            };
                            if let Some(&x) = data.first() {
                                let idx = frames[fi].locals_base + binder;
                                locals_arena[idx] = Value::Int(x);
                                moved_arena[idx] = false;
                                if binder + 1 > frames[fi].locals_used {
                                    frames[fi].locals_used = binder + 1;
                                }
                                for_iters.push((data, 1));
                                frames[fi].block = body;
                                frames[fi].pc = 0;
                                cur_blk = m.functions[cur_id].blocks[body].as_slice();
                            } else {
                                frames[fi].block = exit;
                                frames[fi].pc = 0;
                                cur_blk = m.functions[cur_id].blocks[exit].as_slice();
                            }
                        }
                        ForNext(binder, body, exit) => {
                            if live + 1 > limits.live_values {
                                return Err(error(span, "E_LIMIT", "VM live value limit exceeded"));
                            }
                            let Some((data, index)) = for_iters.last_mut() else {
                                return Err(invalid("ForNext without active iteration"));
                            };
                            if let Some(&x) = data.get(*index) {
                                let idx = frames[fi].locals_base + binder;
                                locals_arena[idx] = Value::Int(x);
                                moved_arena[idx] = false;
                                *index = index
                                    .checked_add(1)
                                    .ok_or_else(|| invalid("iteration index overflow"))?;
                                frames[fi].block = body;
                                frames[fi].pc = 0;
                                cur_blk = m.functions[cur_id].blocks[body].as_slice();
                            } else {
                                for_iters.pop();
                                frames[fi].block = exit;
                                frames[fi].pc = 0;
                                cur_blk = m.functions[cur_id].blocks[exit].as_slice();
                            }
                        }
                        ClearIter => {
                            for_iters
                                .pop()
                                .ok_or_else(|| invalid("break without active iteration"))?;
                        }
                        Unreachable => {
                            return Err(invalid("reached unreachable instruction"));
                        }
                    }
                }
                Ok(())
            })();

            if run_res.is_err() {
                trap_frame_snapshot = frames
                    .iter()
                    .rev()
                    .map(|f| (f.id, f.block, f.pc.saturating_sub(1)))
                    .collect();
            }
            let mut join_err: Option<Error> = None;
            for h in spawned {
                match h.join() {
                    Ok(Ok(child_out)) => {
                        if join_err.is_none() && !child_out.is_empty() {
                            if child_out.len()
                                > crate::engine::MAX_OUTPUT.saturating_sub(output.len())
                            {
                                join_err = Some(error(
                                    &Span::default(),
                                    "E_LIMIT",
                                    "output budget exceeded",
                                ));
                            } else {
                                output.push_str(&child_out);
                            }
                        }
                    }
                    Ok(Err(e)) => {
                        if join_err.is_none() {
                            join_err = Some(e);
                        }
                    }
                    Err(_) => {
                        if join_err.is_none() {
                            join_err = Some(error(
                                &Span::default(),
                                "E_PANIC",
                                "spawned thread panicked",
                            ));
                        }
                    }
                }
            }
            match (run_res, join_err) {
                (Ok(()), None) => Ok(()),
                (Err(e), _) => Err(e),
                (Ok(()), Some(e)) => Err(e),
            }
        });
        result.map_err(|error| Trap {
            error,
            frames: trap_frame_snapshot,
        })?;
        Ok((output, stats))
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
        let result: Result<(), Error> = std::thread::scope(|scope| {
            let mut spawned: Vec<std::thread::ScopedJoinHandle<'_, Result<String, Error>>> =
                Vec::new();
            let run_res = (|| -> Result<(), Error> {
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
                                return Err(error(
                                    span,
                                    "E_MOVE",
                                    "a moved binding cannot be read",
                                ));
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
                                    return Err(error(
                                        span,
                                        "E_LIMIT",
                                        "VM live value limit exceeded",
                                    ));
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
                        Neg | I64 | F64 | U8 | U16 | U32 | U64 | F16 | F32 | BF16 | I8 | I16
                        | I32 | F8E4M3 | I4 | Trit => {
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
                            if let (
                                Value::Tensor { rows, cols, .. },
                                Value::Tensor { cols: n, .. },
                            ) = (&a, &b)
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
                                (Dyn, [v]) => {
                                    charge_tensor(&mut stats, out_cells(v), limits, span)?
                                }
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
                        Spawn(id, d) => {
                            let depth = f.depth + 2 + d;
                            if depth >= max_depth {
                                return Err(error(span, "E_LIMIT", "call depth exceeded"));
                            }
                            fuel.tick(1, span)?;
                            let argc = m
                                .functions
                                .get(id)
                                .ok_or_else(|| invalid("invalid spawn target"))?
                                .params
                                .len();
                            let start = f
                                .stack
                                .len()
                                .checked_sub(argc)
                                .ok_or_else(|| invalid("spawn operand stack underflow"))?;
                            let mut owned_args = Vec::with_capacity(argc);
                            for v in f.stack.drain(start..) {
                                owned_args.push(v.to_owned_send(span)?);
                            }
                            let parent_cancel = values::current_cancel_token();
                            let handle = scope.spawn(move || {
                                let args = owned_args
                                    .into_iter()
                                    .map(values::OwnedValue::into_value)
                                    .collect();
                                let run_fn = || {
                                    self.execute_fast(limits, id, args)
                                        .map(|(s, _)| s)
                                        .map_err(|t| t.error)
                                };
                                if let Some(tok) = parent_cancel {
                                    values::with_cancel(&tok, run_fn)
                                } else {
                                    run_fn()
                                }
                            });
                            spawned.push(handle);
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
            let mut join_err: Option<Error> = None;
            for h in spawned {
                match h.join() {
                    Ok(Ok(child_out)) => {
                        if join_err.is_none() && !child_out.is_empty() {
                            if child_out.len()
                                > crate::engine::MAX_OUTPUT.saturating_sub(output.len())
                            {
                                join_err = Some(error(
                                    &Span::default(),
                                    "E_LIMIT",
                                    "output budget exceeded",
                                ));
                            } else {
                                output.push_str(&child_out);
                            }
                        }
                    }
                    Ok(Err(e)) => {
                        if join_err.is_none() {
                            join_err = Some(e);
                        }
                    }
                    Err(_) => {
                        if join_err.is_none() {
                            join_err = Some(error(
                                &Span::default(),
                                "E_PANIC",
                                "spawned thread panicked",
                            ));
                        }
                    }
                }
            }
            match (run_res, join_err) {
                (Ok(()), None) => Ok(()),
                (Err(e), _) => Err(e),
                (Ok(()), Some(e)) => Err(e),
            }
        });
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
