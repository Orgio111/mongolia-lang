//! VM-local MNG3 execution. Device handles never enter bytecode or escape a run.
use super::{execute::charge_tensor, *};
use crate::engine::{
    device,
    resident::{ResidentSession, Telemetry, TensorHandle},
    tensor,
    values::{Fuel, Value},
};
use crate::frontend::Builtin;
use std::{cell::RefCell, path::Path, rc::Rc};

impl Executable {
    pub fn run_cuda(&self, worker: &Path) -> Result<String, Error> {
        self.execute_cuda(worker, Limits::default())
            .map(|(out, _, _)| out)
    }

    /// Execute with the same logical allocation and instruction limits as `execute`.
    /// Rank-2 f64 add, matmul and sum can share MNG3 storage. Mixed programs
    /// also use an MNG2 session for the remaining CUDA kernels. The optional
    /// transfer and launch counters cover MNG3 only; `None` means legacy-only.
    pub fn execute_cuda(
        &self,
        worker: &Path,
        limits: Limits,
    ) -> Result<(String, Statistics, Option<Telemetry>), Error> {
        // Use verified output types: scalar arithmetic must not require MNG3.
        let (mut supported, mut legacy) = (false, false);
        verify(&self.0, |f, b, pc, _, ty| {
            let tensor = matches!(ty, Some(Type::Tensor(..) | Type::TensorDyn));
            let block = &self.0.functions[f].blocks[b];
            match block[pc].op {
                // A result immediately consumed by print/drop cannot feed a
                // chain. Keep programs made only of isolated calls on MNG2.
                Op::Add | Op::Matmul if tensor => {
                    supported |=
                        !matches!(block.get(pc + 1).map(|i| i.op), Some(Op::Print | Op::Drop));
                }
                Op::Sub | Op::Mul | Op::Div if tensor => legacy = true,
                _ => {}
            }
        })?;
        // Older workers close the socket on unknown magic. Negotiate only
        // before execution: never replay effects or retry a failed kernel.
        let mut chain = if supported {
            ResidentSession::new(worker).ok().map(Chain::new)
        } else {
            None
        };
        let span = Span::default();
        let session = if chain.is_none() || legacy {
            Some(device::Session::new(worker, &span)?)
        } else {
            None
        };
        let result = self.execute_on2(
            limits,
            |_, _, _, _, _| {},
            session.as_ref().map(device::Worker::Cuda),
            chain.as_mut(),
        );
        let cleanup = session.map(|s| s.finish(&span)).transpose();
        let (output, stats) = result.map_err(|t| t.error)?;
        cleanup?;
        let telemetry = chain.map(Chain::finish).transpose()?;
        Ok((output, stats, telemetry))
    }
}

#[derive(Debug)]
enum Storage {
    Host(Vec<f64>),
    Device(TensorHandle),
}
/// Aliases share immutable contents, not a mutable language-level tensor.
#[derive(Debug)]
pub(in crate::engine) struct Buffer {
    shape: (usize, usize),
    storage: RefCell<Storage>,
}
impl Buffer {
    fn new(shape: (usize, usize), storage: Storage) -> Rc<Self> {
        Rc::new(Self {
            shape,
            storage: RefCell::new(storage),
        })
    }
    pub(super) fn len(&self) -> usize {
        self.shape.0.saturating_mul(self.shape.1)
    }
}

pub(super) struct Chain {
    session: ResidentSession,
    // The registry owns one reference per slot. Stack, locals and suspended
    // calls own the others. Reclaim only after the last such alias disappears.
    live: Vec<Rc<Buffer>>,
}
impl Chain {
    fn new(session: ResidentSession) -> Self {
        Self {
            session,
            live: Vec::new(),
        }
    }
    fn finish(mut self) -> Result<Telemetry, Error> {
        self.collect()?;
        let stats = self.session.telemetry()?;
        self.session.close()?;
        Ok(stats)
    }
    fn collect(&mut self) -> Result<(), Error> {
        let mut i = 0;
        while i < self.live.len() {
            if Rc::strong_count(&self.live[i]) == 1 {
                let dead = self.live.swap_remove(i);
                if let Storage::Device(h) = &*dead.storage.borrow() {
                    self.session.release(h)?;
                };
            } else {
                i += 1;
            }
        }
        // Reserve two inputs and one output within the worker's 64 slots.
        // Long-lived locals may outnumber slots; spill rather than losing them.
        while self.live.len() > 61 {
            let buf = self.live.remove(0);
            let mut storage = buf.storage.borrow_mut();
            if let Storage::Device(h) = &*storage {
                let data = self.session.download(h)?;
                self.session.release(h)?;
                *storage = Storage::Host(data);
            }
        }
        Ok(())
    }
    fn upload(&mut self, buf: &Rc<Buffer>) -> Result<TensorHandle, Error> {
        let mut storage = buf.storage.borrow_mut();
        match &*storage {
            Storage::Device(h) => Ok(h.clone()),
            Storage::Host(data) => {
                let h = self.session.upload(buf.shape.0, buf.shape.1, data)?;
                *storage = Storage::Device(h.clone());
                self.live.push(buf.clone());
                Ok(h)
            }
        }
    }
    fn share(v: &mut Value<'_>, span: &Span) -> Result<(), Error> {
        match v {
            Value::Tensor { rows, cols, data } => {
                *v = Value::Cuda(
                    Buffer::new((*rows, *cols), Storage::Host(std::mem::take(data))),
                    false,
                )
            }
            Value::Dyn(t) if t.rank() == 2 && t.dtype() == tensor::TensorDtype::F64 => {
                let data = t.to_dense_f64(span)?;
                *v = Value::Cuda(
                    Buffer::new((t.shape()[0], t.shape()[1]), Storage::Host(data)),
                    true,
                );
            }
            _ => {}
        }
        Ok(())
    }
    // The VM has already charged the logical allocation. Spend the same
    // read fuel before packing a view, even when the buffer is shared.
    pub(super) fn read<'a>(
        v: &mut Value<'a>,
        fuel: &mut Fuel,
        span: &Span,
    ) -> Result<Value<'a>, Error> {
        let cells = match v {
            Value::Tensor { data, .. } => data.len(),
            Value::Dyn(t) if t.rank() == 2 && t.dtype() == tensor::TensorDtype::F64 => t.elements(),
            Value::Cuda(buf, _) => buf.len(),
            _ => return crate::engine::values::read(v, fuel, span),
        };
        fuel.tick(cells, span)?;
        Self::share(v, span)?;
        Ok(v.clone())
    }
    fn materialize(&mut self, v: &mut Value<'_>, span: &Span) -> Result<(), Error> {
        let Value::Cuda(buf, dynamic) = v else {
            return Ok(());
        };
        let (rows, cols) = buf.shape;
        let data = match &*buf.storage.borrow() {
            Storage::Device(h) => self.session.download(h)?,
            Storage::Host(data) => {
                let mut out = tensor::allocate(buf.len(), span)?;
                out.copy_from_slice(data);
                out
            }
        };
        *v = if *dynamic {
            Value::Dyn(tensor::TensorData::fresh_f64(vec![rows, cols], data, span)?)
        } else {
            Value::Tensor { rows, cols, data }
        };
        Ok(())
    }
    /// Return true when the instruction was completed. For host boundaries
    /// restore ordinary Values before the original dispatcher runs.
    pub(super) fn step(
        &mut self,
        op: Op,
        stack: &mut Vec<Value<'_>>,
        fuel: &mut Fuel,
        stats: &mut Statistics,
        limits: Limits,
        span: &Span,
    ) -> Result<bool, Error> {
        let n = match op {
            Op::Add | Op::Matmul | Op::Sub | Op::Mul | Op::Div => 2,
            Op::Print => 1,
            Op::Builtin(_, n) | Op::Data(_, _, n) => n,
            _ => return Ok(false),
        };
        let start = stack
            .len()
            .checked_sub(n)
            .ok_or_else(|| invalid("operand stack underflow"))?;
        let args = &mut stack[start..];
        let result = match op {
            Op::Add | Op::Matmul => {
                for v in &mut *args {
                    Self::share(v, span)?;
                }
                if let [Value::Cuda(a, dynamic), Value::Cuda(b, _)] = args {
                    let (m, k) = a.shape;
                    let (j, n) = b.shape;
                    let cells = area(m, if op == Op::Matmul { n } else { k }, span)?;
                    charge_tensor(stats, cells, limits, span)?;
                    let work = if op == Op::Matmul {
                        tensor::product_area((m, k), (j, n), span)?;
                        cells
                            .checked_mul(k)
                            .ok_or_else(|| error(span, "E_LIMIT", "matrix work overflow"))?
                    } else {
                        if a.shape != b.shape {
                            return Err(error(span, "E_SHAPE", "elementwise shapes differ"));
                        }
                        cells
                    };
                    fuel.tick(work, span)?;
                    self.collect()?;
                    let (x, y) = (self.upload(a)?, self.upload(b)?);
                    let handle = if op == Op::Matmul {
                        self.session.matmul(&x, &y)?
                    } else {
                        self.session.add(&x, &y)?
                    };
                    let buf = Buffer::new(handle.shape(), Storage::Device(handle));
                    self.live.push(buf.clone());
                    Some(Value::Cuda(buf, *dynamic))
                } else {
                    None
                }
            }
            Op::Builtin(id, _) => {
                let builtin = Builtin::from_id(id);
                if builtin == Some(Builtin::Sum) || builtin == Some(Builtin::Transpose) {
                    for v in &mut *args {
                        Self::share(v, span)?;
                    }
                }
                match (builtin, &*args) {
                    (Some(Builtin::Sum), [Value::Cuda(a, _)]) => {
                        fuel.tick(a.len(), span)?;
                        self.collect()?;
                        let h = self.upload(a)?;
                        let total = self.session.sum(&h)?;
                        let data = self.session.download(&total)?;
                        self.session.release(&total)?;
                        Some(Value::Float(data[0]))
                    }
                    (Some(Builtin::Transpose), [Value::Cuda(a, dynamic)]) => {
                        fuel.tick(a.len(), span)?;
                        self.collect()?;
                        let h = self.upload(a)?;
                        let transposed = self.session.transpose(&h)?;
                        let buf = Buffer::new(transposed.shape(), Storage::Device(transposed));
                        self.live.push(buf.clone());
                        Some(Value::Cuda(buf, *dynamic))
                    }
                    (Some(Builtin::Dyn), [Value::Cuda(a, false)]) => {
                        charge_tensor(stats, a.len(), limits, span)?;
                        fuel.tick(a.len(), span)?;
                        Some(Value::Cuda(a.clone(), true))
                    }
                    (Some(Builtin::Rows), [Value::Cuda(a, _)]) => {
                        Some(Value::Int(a.shape.0 as i64))
                    }
                    (Some(Builtin::Cols), [Value::Cuda(a, _)]) => {
                        Some(Value::Int(a.shape.1 as i64))
                    }
                    (Some(Builtin::Dim), [Value::Cuda(a, true), Value::Int(axis)]) => {
                        let dim = match axis {
                            0 => a.shape.0,
                            1 => a.shape.1,
                            _ => return Err(error(span, "E_SHAPE", "tensor axis out of bounds")),
                        };
                        Some(Value::Int(dim as i64))
                    }
                    (Some(Builtin::Rank), [Value::Cuda(_, true)]) => Some(Value::Int(2)),
                    (Some(Builtin::Numel), [Value::Cuda(a, true)]) => {
                        fuel.tick(a.len(), span)?;
                        Some(Value::Int(a.len() as i64))
                    }
                    _ => None,
                }
            }
            _ => None,
        };
        if let Some(v) = result {
            stack.truncate(start);
            stack.push(v);
            Ok(true)
        } else {
            for v in args {
                self.materialize(v, span)?;
            }
            Ok(false)
        }
    }
}
