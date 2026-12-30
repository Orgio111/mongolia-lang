use super::{
    area, error,
    tensor::{allocate, allocate_bf16, allocate_fp16, TensorData, MAX_RANK},
    validate,
    values::{self, Fuel, Value},
    CheckedProgram, Signatures, MAX_DEPTH, MAX_ELEMENTS, MAX_STEPS,
};
use crate::frontend::{Error, Expr, ExprKind, Program, Span, Stmt, Type};
use std::{borrow::Cow, collections::HashMap, path::Path};

/// Immutable lexical bindings used by the reference runtime.
///
/// Blocks keep a checkpoint into one binding stack instead of cloning every
/// visible value. Tensor and string copies therefore remain explicit at
/// `values::read`; source-level references, views, mutation, and ownership syntax
/// remain unsupported.
struct Scope<'ast> {
    bindings: Vec<(&'ast str, Option<Value<'ast>>)>,
}

impl<'ast> Scope<'ast> {
    fn new() -> Self {
        Self {
            bindings: Vec::new(),
        }
    }

    fn mark(&self) -> usize {
        self.bindings.len()
    }

    fn bind(&mut self, name: &'ast str, value: Value<'ast>, span: &Span) -> Result<(), Error> {
        self.bindings
            .try_reserve(1)
            .map_err(|_| error(span, "E_ALLOCATION", "scope allocation failed"))?;
        self.bindings.push((name, Some(value)));
        Ok(())
    }

    fn restore(&mut self, mark: usize) {
        self.bindings.truncate(mark);
    }

    fn read(&self, name: &str, span: &Span) -> Result<&Value<'ast>, Error> {
        let (_, value) = self
            .bindings
            .iter()
            .rev()
            .find(|(bound_name, _)| *bound_name == name)
            .ok_or_else(|| error(span, "E_NAME", "binding unavailable"))?;
        value
            .as_ref()
            .ok_or_else(|| error(span, "E_MOVE", "a moved binding cannot be read"))
    }

    fn assign(&mut self, name: &str, value: Value<'ast>, span: &Span) -> Result<(), Error> {
        let (_, slot) = self
            .bindings
            .iter_mut()
            .rev()
            .find(|(bound_name, _)| *bound_name == name)
            .ok_or_else(|| error(span, "E_NAME", "binding unavailable"))?;
        *slot = Some(value);
        Ok(())
    }

    fn take(&mut self, name: &str, span: &Span) -> Result<Value<'ast>, Error> {
        let (_, value) = self
            .bindings
            .iter_mut()
            .rev()
            .find(|(bound_name, _)| *bound_name == name)
            .ok_or_else(|| error(span, "E_NAME", "binding unavailable"))?;
        value
            .take()
            .ok_or_else(|| error(span, "E_MOVE", "a moved binding cannot be moved again"))
    }
}

type SpawnHandle<'scope> = std::thread::ScopedJoinHandle<'scope, Result<String, Error>>;

struct Machine<'table, 'ast, 'scope, 'env> {
    signatures: &'table Signatures<'ast>,
    derivatives: &'ast HashMap<String, crate::frontend::Function>,
    fuel: Fuel,
    output: String,
    worker: Option<super::device::Worker<'ast>>,
    spawn_scope: Option<&'scope std::thread::Scope<'scope, 'env>>,
    spawned: Vec<SpawnHandle<'scope>>,
}

fn join_spawned(handles: Vec<SpawnHandle<'_>>, output: &mut String) -> Result<(), Error> {
    let mut first_err: Option<Error> = None;
    for handle in handles {
        match handle.join() {
            Ok(Ok(child_out)) => {
                if first_err.is_none() && !child_out.is_empty() {
                    if child_out.len() > super::MAX_OUTPUT.saturating_sub(output.len()) {
                        first_err =
                            Some(error(&Span::default(), "E_LIMIT", "output budget exceeded"));
                    } else {
                        output.push_str(&child_out);
                    }
                }
            }
            Ok(Err(e)) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
            Err(_) => {
                if first_err.is_none() {
                    first_err = Some(error(
                        &Span::default(),
                        "E_PANIC",
                        "spawned thread panicked",
                    ));
                }
            }
        }
    }
    match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

enum Flow<'ast> {
    Normal,
    Return(Value<'ast>),
    Break,
    Continue,
}

/// Convenience entry point for callers holding an unchecked AST.
pub fn run(program: &Program) -> Result<String, Error> {
    validate(program)?.run()
}

/// Runtime argument for [`CheckedProgram::call`].
///
/// The scalar set mirrors the public numeric constructors; tensors are
/// rank-2 f64 ([`Arg::TensorF64`]), BF16 ([`Arg::TensorBF16`]), FP16
/// ([`Arg::TensorFP16`]) or runtime-shaped
/// ([`Arg::TensorDyn`], rank `1..=4`). Matching a parameter is strict:
/// [`Arg::F64`] only fits an `f64` parameter, [`Arg::I64`] only `i64`,
/// [`Arg::Bool`] only `bool`; there is no implicit numeric conversion at
/// this boundary (source-level casts remain the only conversion path).
/// [`Arg::TensorF64`] only fits a static `Tensor<f64,[R,C]>` parameter
/// with exactly those dimensions; [`Arg::TensorBF16`] fits
/// `Tensor<bf16,[R,C]>`; [`Arg::TensorFP16`] fits `Tensor<f16,[R,C]>`;
/// [`Arg::TensorDyn`] only fits a `TensorDyn` parameter.
/// Non-finite f64 values are rejected at call time.
#[derive(Clone, Debug)]
pub enum Arg {
    F64(f64),
    I64(i64),
    Bool(bool),
    TensorF64 {
        rows: usize,
        cols: usize,
        data: Vec<f64>,
    },
    TensorBF16 {
        rows: usize,
        cols: usize,
        data: Vec<u16>,
    },
    TensorFP16 {
        rows: usize,
        cols: usize,
        data: Vec<u16>,
    },
    /// N02 runtime-shaped tensor (shape validated against data length).
    TensorDyn {
        shape: Vec<usize>,
        data: Vec<f64>,
    },
}

impl CheckedProgram<'_> {
    /// Execute with fresh call frames, work budget and buffered output on each invocation.
    pub fn run(&self) -> Result<String, Error> {
        let span = Span { start: 0, end: 0 };
        std::thread::scope(|scope| {
            let mut machine = Machine {
                signatures: &self.signatures,
                derivatives: &self.derivatives,
                fuel: Fuel(MAX_STEPS),
                output: String::new(),
                worker: None,
                spawn_scope: Some(scope),
                spawned: Vec::new(),
            };
            let call_res = machine.call("main", Vec::new(), 0, &span);
            let spawned = std::mem::take(&mut machine.spawned);
            let mut out = machine.output;
            let join_res = join_spawned(spawned, &mut out);
            match (call_res, join_res) {
                (Ok(_), Ok(())) => Ok(out),
                (Err(e), Ok(())) if e.code == "E_EXIT" => Ok(out),
                (Err(e), _) => Err(e),
                (Ok(_), Err(e)) => Err(e),
            }
        })
    }
    /// Execute with a cooperative cancellation / deadline token, cleanly releasing resources.
    pub fn run_with_cancel(&self, cancel: &values::CancelToken) -> Result<String, Error> {
        values::with_cancel(cancel, || self.run())
    }
    pub fn run_cuda(&self, worker: &Path) -> Result<String, Error> {
        let span = Span { start: 0, end: 0 };
        let session = super::device::Session::new(worker, &span)?;
        let (result, output) = std::thread::scope(|scope| {
            let mut machine = Machine {
                signatures: &self.signatures,
                derivatives: &self.derivatives,
                fuel: Fuel(MAX_STEPS),
                output: String::new(),
                worker: Some(super::device::Worker::Cuda(&session)),
                spawn_scope: Some(scope),
                spawned: Vec::new(),
            };
            let result = machine.call("main", Vec::new(), 0, &span);
            let spawned = std::mem::take(&mut machine.spawned);
            let mut out = machine.output;
            let join_res = join_spawned(spawned, &mut out);
            (result.and(join_res), out)
        });
        let cleanup = session.finish(&span);
        result?;
        cleanup?;
        Ok(output)
    }
    /// Call any checked function with runtime arguments, returning buffered
    /// output (print text). Compile once via [`super::validate`], call many
    /// times: parameters come from `args`, never from source text.
    ///
    /// Boundary contract: the function must exist ([`self`] signatures win
    /// over generated derivatives, exactly as in `Machine::call`), `args`
    /// must match its parameters in count and kind. Scalars match strictly
    /// — `Arg::F64` is only an `f64`, `Arg::I64` only an `i64`, `Arg::Bool`
    /// only a `bool`; no implicit numeric conversion is applied (SPEC:
    /// "Scalars do not implicitly convert"). `Arg::TensorF64` only fits a
    /// `Tensor<f64,[R,C]>` parameter of exactly that static shape;
    /// `Arg::TensorBF16` fits `Tensor<bf16,[R,C]>`;
    /// `Arg::TensorFP16` fits `Tensor<f16,[R,C]>`;
    /// `Arg::TensorDyn` only a `TensorDyn` parameter; tensors are never
    /// reshaped or converted across kinds at this boundary. Tensor shape
    /// and finiteness are validated before any cell is copied: dimensions
    /// must be positive, rank at most 4, and the element product (checked
    /// arithmetic) at most `MAX_ELEMENTS` and equal to the data length, so
    /// a huge declared shape with tiny data fails without allocating.
    /// Every violation is an ordinary `Err` and nothing is executed.
    pub fn call(&self, name: &str, args: &[Arg]) -> Result<String, Error> {
        self.call_on(name, args, None)
    }
    /// Like [`Self::call`], with one persistent CUDA session for device ops.
    pub fn call_cuda(&self, name: &str, args: &[Arg], worker: &Path) -> Result<String, Error> {
        let span = Span { start: 0, end: 0 };
        let session = super::device::Session::new(worker, &span)?;
        let result = self.call_on(name, args, Some(super::device::Worker::Cuda(&session)));
        let cleanup = session.finish(&span);
        match (result, cleanup) {
            (Ok(out), Ok(())) => Ok(out),
            (Err(e), _) => Err(e),
            (Ok(_), Err(e)) => Err(e),
        }
    }

    /// Create a persistent CUDA session whose worker process (and
    /// session-resident device buffer pool) stays alive across multiple
    /// [`PersistentCudaSession::call_cuda`] invocations.
    /// Allocations can be reused; each operation still transfers inputs and outputs.
    pub fn persistent_cuda_session(&self, worker: &Path) -> Result<PersistentCudaSession, Error> {
        let span = Span { start: 0, end: 0 };
        PersistentCudaSession::new(worker, &span)
    }

    fn call_on(
        &self,
        name: &str,
        args: &[Arg],
        worker: Option<super::device::Worker<'_>>,
    ) -> Result<String, Error> {
        let span = Span { start: 0, end: 0 };
        let function = self
            .signatures
            .get(name)
            .map(|&(_, f)| f)
            .or_else(|| self.derivatives.get(name))
            .ok_or_else(|| error(&span, "E_NAME", format!("function {name} is unavailable")))?;
        if args.len() != function.params.len() {
            return Err(error(
                &span,
                "E_ARGUMENTS",
                format!(
                    "{name} expects {} arguments, found {}",
                    function.params.len(),
                    args.len()
                ),
            ));
        }
        let mut values = Vec::with_capacity(args.len());
        for ((param, ty), arg) in function.params.iter().zip(args.iter()) {
            values.push(bound_arg(param, ty, arg, &span)?);
        }
        std::thread::scope(|scope| {
            let mut machine = Machine {
                signatures: &self.signatures,
                derivatives: &self.derivatives,
                fuel: Fuel(MAX_STEPS),
                output: String::new(),
                worker,
                spawn_scope: Some(scope),
                spawned: Vec::new(),
            };
            let call_res = machine.call(name, values, 0, &span);
            let spawned = std::mem::take(&mut machine.spawned);
            let mut out = machine.output;
            let join_res = join_spawned(spawned, &mut out);
            call_res.and(join_res).map(|()| out)
        })
    }
}

/// A CUDA session whose worker process (and session-resident device buffer
/// pool) stays alive across multiple [`call_cuda`](Self::call_cuda)
/// invocations. Scratch allocations persist, not tensor values.
/// Use [`close`](Self::close) to release device memory.
pub struct PersistentCudaSession {
    session: super::device::Session,
}

impl PersistentCudaSession {
    pub const WORK_LIMIT: usize = MAX_STEPS;
    /// Create a persistent CUDA session connected to `worker`.
    pub fn new(worker: &Path, span: &Span) -> Result<Self, Error> {
        Ok(Self {
            session: super::device::Session::new(worker, span)?,
        })
    }

    /// Call a checked function on the persistent device session.
    /// The worker and its device-resident buffers survive this call.
    pub fn call_cuda(
        &self,
        program: &CheckedProgram,
        name: &str,
        args: &[Arg],
    ) -> Result<String, Error> {
        program.call_on(name, args, Some(super::device::Worker::Cuda(&self.session)))
    }

    /// Gracefully close the persistent session and release device memory.
    pub fn close(&self) -> Result<(), Error> {
        let span = Span { start: 0, end: 0 };
        self.session.finish(&span)
    }
}

/// Check one runtime argument against its declared parameter type and, for
/// tensors, validate the full shape before copying any cell. Kinds match
/// strictly; no numeric conversion is applied at this boundary.
fn bound_arg<'ast>(param: &str, ty: &Type, arg: &Arg, span: &Span) -> Result<Value<'ast>, Error> {
    match (ty, arg) {
        (Type::F64, Arg::F64(x)) => {
            if !x.is_finite() {
                return Err(error(span, "E_TYPE", "non-finite f64 argument"));
            }
            Ok(Value::Float(*x))
        }
        (Type::I64, Arg::I64(x)) => Ok(Value::Int(*x)),
        (Type::Bool, Arg::Bool(b)) => Ok(Value::Bool(*b)),
        (
            Type::Tensor(rows, cols),
            Arg::TensorF64 {
                rows: r,
                cols: c,
                data,
            },
        ) => {
            if r != rows || c != cols {
                return Err(error(
                    span,
                    "E_SHAPE",
                    format!("parameter {param} expects tensor [{rows}, {cols}], found [{r}, {c}]"),
                ));
            }
            let cells = tensor_cells(&[*r, *c], span)?;
            if data.len() != cells {
                return Err(error(
                    span,
                    "E_SHAPE",
                    format!(
                        "parameter {param} tensor data must have {cells} cells, found {}",
                        data.len()
                    ),
                ));
            }
            if data.iter().any(|x| !x.is_finite()) {
                return Err(error(span, "E_TYPE", "tensor argument must be finite"));
            }
            let mut copy = allocate(cells, span)?;
            copy.copy_from_slice(data);
            Ok(Value::Tensor {
                rows: *r,
                cols: *c,
                data: copy,
            })
        }
        (Type::TensorDyn, Arg::TensorDyn { shape, data }) => {
            let cells = tensor_cells(shape, span)?;
            if data.len() != cells {
                return Err(error(
                    span,
                    "E_SHAPE",
                    format!(
                        "parameter {param} tensor data must have {cells} cells for shape {shape:?}, found {}",
                        data.len()
                    ),
                ));
            }
            if data.iter().any(|x| !x.is_finite()) {
                return Err(error(span, "E_TYPE", "tensor argument must be finite"));
            }
            let mut copy = allocate(cells, span)?;
            copy.copy_from_slice(data);
            Ok(Value::Dyn(TensorData::fresh_f64(
                shape.clone(),
                copy,
                span,
            )?))
        }
        (
            Type::TensorBF16(rows, cols),
            Arg::TensorBF16 {
                rows: r,
                cols: c,
                data,
            },
        ) => {
            if r != rows || c != cols {
                return Err(error(
                    span,
                    "E_SHAPE",
                    format!("parameter {param} expects tensor [{rows}, {cols}], found [{r}, {c}]"),
                ));
            }
            let cells = tensor_cells(&[*r, *c], span)?;
            if data.len() != cells {
                return Err(error(
                    span,
                    "E_SHAPE",
                    format!(
                        "parameter {param} tensor data must have {cells} cells, found {}",
                        data.len()
                    ),
                ));
            }
            let mut copy = allocate_bf16(cells, span)?;
            copy.copy_from_slice(data);
            Ok(Value::TensorBF16 {
                rows: *r,
                cols: *c,
                data: copy,
            })
        }
        (
            Type::TensorFP16(rows, cols),
            Arg::TensorFP16 {
                rows: r,
                cols: c,
                data,
            },
        ) => {
            if r != rows || c != cols {
                return Err(error(
                    span,
                    "E_SHAPE",
                    format!("parameter {param} expects tensor [{rows}, {cols}], found [{r}, {c}]"),
                ));
            }
            let cells = tensor_cells(&[*r, *c], span)?;
            if data.len() != cells {
                return Err(error(
                    span,
                    "E_SHAPE",
                    format!(
                        "parameter {param} tensor data must have {cells} cells, found {}",
                        data.len()
                    ),
                ));
            }
            let mut copy = allocate_fp16(cells, span)?;
            copy.copy_from_slice(data);
            Ok(Value::TensorFP16 {
                rows: *r,
                cols: *c,
                data: copy,
            })
        }
        _ => Err(error(
            span,
            "E_TYPE",
            format!("parameter {param} expects {ty:?}, found {}", arg_kind(arg)),
        )),
    }
}

fn arg_kind(arg: &Arg) -> &'static str {
    match arg {
        Arg::F64(_) => "f64",
        Arg::I64(_) => "i64",
        Arg::Bool(_) => "bool",
        Arg::TensorF64 { .. } => "Tensor<f64,[_,_]> tensor",
        Arg::TensorBF16 { .. } => "Tensor<bf16,[_,_]> tensor",
        Arg::TensorFP16 { .. } => "Tensor<f16,[_,_]> tensor",
        Arg::TensorDyn { .. } => "TensorDyn tensor",
    }
}

/// Checked element count for a runtime tensor shape: rank `1..=4`, every
/// dimension positive, checked product at most `MAX_ELEMENTS`. This runs
/// before any allocation or copy, so a huge declared shape with tiny data
/// is rejected by arithmetic alone.
fn tensor_cells(shape: &[usize], span: &Span) -> Result<usize, Error> {
    if shape.is_empty() || shape.len() > MAX_RANK {
        return Err(error(
            span,
            "E_SHAPE",
            format!("tensor rank {} is outside 1..={MAX_RANK}", shape.len()),
        ));
    }
    let mut cells = 1usize;
    for &dim in shape {
        if dim == 0 {
            return Err(error(span, "E_SHAPE", "tensor dimensions must be positive"));
        }
        cells = cells
            .checked_mul(dim)
            .filter(|n| *n <= MAX_ELEMENTS)
            .ok_or_else(|| {
                error(
                    span,
                    "E_LIMIT",
                    "tensor allocation exceeds element limit or overflows",
                )
            })?;
    }
    Ok(cells)
}

impl<'table, 'ast, 'scope, 'env> Machine<'table, 'ast, 'scope, 'env>
where
    'table: 'scope,
    'ast: 'scope,
{
    fn call(
        &mut self,
        name: &str,
        args: Vec<Value<'ast>>,
        depth: usize,
        span: &Span,
    ) -> Result<Value<'ast>, Error> {
        if depth >= MAX_DEPTH {
            return Err(error(span, "E_LIMIT", "call depth exceeded"));
        }
        self.fuel.tick(1, span)?;
        let function = self
            .signatures
            .get(name)
            .map(|&(_, f)| f)
            .or_else(|| self.derivatives.get(name))
            .ok_or_else(|| error(span, "E_NAME", "function unavailable"))?;
        if function.meta.is_extern_decl {
            return Err(error(
                span,
                "E_FFI",
                format!("extern function '{name}' requires native FFI binding"),
            ));
        }
        let mut env = Scope::new();
        for ((name, ty), value) in function.params.iter().zip(args) {
            let value = if super::checker::is_numeric_type(ty) {
                values::cast(ty, value, span)?
            } else {
                value
            };
            env.bind(name.as_str(), value, span)?;
        }
        match self.exec_block(&function.body, &mut env, depth)? {
            Flow::Normal => Ok(Value::Unit),
            Flow::Return(value) => {
                if super::checker::is_numeric_type(&function.result) {
                    values::cast(&function.result, value, &function.span)
                } else {
                    Ok(value)
                }
            }
            Flow::Break | Flow::Continue => Err(error(
                &function.span,
                "E_CONTROL",
                "loop control escaped function body",
            )),
        }
    }

    fn exec_block(
        &mut self,
        statements: &'ast [Stmt],
        env: &mut Scope<'ast>,
        depth: usize,
    ) -> Result<Flow<'ast>, Error> {
        let mark = env.mark();
        let result = (|| {
            for statement in statements {
                self.fuel.tick(1, &Span::default())?;
                let flow = match statement {
                    Stmt::TryLet(name, annotation, expr) => {
                        match values::propagate(self.eval(expr, env, depth + 1)?)? {
                            std::ops::ControlFlow::Continue(value) => {
                                let value = match annotation {
                                    Some(ty) if super::checker::is_numeric_type(ty) => {
                                        values::cast(ty, value, &expr.span)?
                                    }
                                    _ => value,
                                };
                                env.bind(name.as_str(), value, &expr.span)?;
                                Flow::Normal
                            }
                            std::ops::ControlFlow::Break(value) => Flow::Return(value),
                        }
                    }
                    Stmt::Let(name, annotation, expr)
                    | Stmt::MutLet(name, annotation, expr)
                    | Stmt::PlacedLet {
                        name,
                        ty: annotation,
                        expr,
                        ..
                    } => {
                        let value = self.eval(expr, env, depth + 1)?;
                        let value = match annotation {
                            Some(ty) if super::checker::is_numeric_type(ty) => {
                                values::cast(ty, value, &expr.span)?
                            }
                            _ => value,
                        };
                        env.bind(name.as_str(), value, &expr.span)?;
                        Flow::Normal
                    }
                    Stmt::Assign(name, expr, span) => {
                        let value = self.eval(expr, env, depth + 1)?;
                        env.assign(name.as_str(), value, span)?;
                        Flow::Normal
                    }
                    Stmt::Each(seq, handler) => {
                        let Value::Seq(data) = self.eval(seq, env, depth + 1)? else {
                            return Err(error(&seq.span, "E_TYPE", "invalid iteration value"));
                        };
                        for &v in data.iter() {
                            self.fuel.tick(1, &seq.span)?;
                            self.call(handler, vec![Value::Int(v)], depth + 1, &seq.span)?;
                        }
                        Flow::Normal
                    }
                    Stmt::If {
                        condition,
                        then_body,
                        else_body,
                        ..
                    } => {
                        let condition = self.eval(condition, env, depth + 1)?;
                        let Value::Bool(condition) = condition else {
                            return Err(error(
                                &Span::default(),
                                "E_TYPE",
                                "if condition must be bool",
                            ));
                        };
                        let body = if condition {
                            then_body.as_slice()
                        } else {
                            else_body.as_deref().unwrap_or(&[])
                        };
                        self.exec_block(body, env, depth + 1)?
                    }
                    Stmt::For {
                        binder,
                        sequence,
                        body,
                        ..
                    } => {
                        let Value::Seq(data) = self.eval(sequence, env, depth + 1)? else {
                            return Err(error(
                                &sequence.span,
                                "E_TYPE",
                                "for requires an integer sequence",
                            ));
                        };
                        let mut loop_flow = Flow::Normal;
                        for &value in data.iter() {
                            self.fuel.tick(1, &sequence.span)?;
                            let iteration_mark = env.mark();
                            env.bind(binder.as_str(), Value::Int(value), &sequence.span)?;
                            let iteration_result = self.exec_block(body, env, depth + 1);
                            env.restore(iteration_mark);
                            match iteration_result? {
                                Flow::Normal | Flow::Continue => {}
                                Flow::Break => break,
                                Flow::Return(value) => {
                                    loop_flow = Flow::Return(value);
                                    break;
                                }
                            }
                        }
                        loop_flow
                    }
                    Stmt::While {
                        condition, body, ..
                    } => {
                        let mut loop_flow = Flow::Normal;
                        loop {
                            self.fuel.tick(1, &condition.span)?;
                            let Value::Bool(condition_value) =
                                self.eval(condition, env, depth + 1)?
                            else {
                                return Err(error(
                                    &condition.span,
                                    "E_TYPE",
                                    "while condition must be bool",
                                ));
                            };
                            if !condition_value {
                                break;
                            }
                            let iteration_mark = env.mark();
                            let iteration_result = self.exec_block(body, env, depth + 1);
                            env.restore(iteration_mark);
                            match iteration_result? {
                                Flow::Normal | Flow::Continue => {}
                                Flow::Break => break,
                                Flow::Return(value) => {
                                    loop_flow = Flow::Return(value);
                                    break;
                                }
                            }
                        }
                        loop_flow
                    }
                    Stmt::Break(_) => Flow::Break,
                    Stmt::Continue(_) => Flow::Continue,
                    Stmt::Return(expr) => Flow::Return(if let Some(expr) = expr {
                        self.eval(expr, env, depth + 1)?
                    } else {
                        Value::Unit
                    }),
                    Stmt::Expr(expr) => {
                        self.eval(expr, env, depth + 1)?;
                        Flow::Normal
                    }
                    Stmt::Print(expr) => {
                        let value = self.eval(expr, env, depth + 1)?;
                        value.print_line(&mut self.output, &expr.span)?;
                        Flow::Normal
                    }
                    Stmt::Spawn { body, span } => {
                        let Some(scope) = self.spawn_scope else {
                            return Err(error(span, "E_CONTROL", "spawn scope unavailable"));
                        };
                        let mut snapshot = Vec::with_capacity(env.bindings.len());
                        for (name, val_opt) in &env.bindings {
                            let owned = match val_opt {
                                Some(v) => Some(v.to_owned_send(span)?),
                                None => None,
                            };
                            snapshot.push((*name, owned));
                        }
                        let signatures = self.signatures;
                        let derivatives = self.derivatives;
                        let spawn_span = *span;
                        let next_depth = depth + 1;
                        let parent_cancel = values::current_cancel_token();
                        let handle = scope.spawn(move || {
                            let run_child = || {
                                let mut child_env = Scope {
                                    bindings: snapshot
                                        .into_iter()
                                        .map(|(n, v)| (n, v.map(values::OwnedValue::into_value)))
                                        .collect(),
                                };
                                std::thread::scope(|inner_scope| {
                                    let mut child = Machine {
                                        signatures,
                                        derivatives,
                                        fuel: Fuel(MAX_STEPS),
                                        output: String::new(),
                                        worker: None,
                                        spawn_scope: Some(inner_scope),
                                        spawned: Vec::new(),
                                    };
                                    let flow = child.exec_block(body, &mut child_env, next_depth);
                                    let children = std::mem::take(&mut child.spawned);
                                    let mut out = child.output;
                                    let join_res = join_spawned(children, &mut out);
                                    match flow? {
                                        Flow::Normal => join_res.map(|()| out),
                                        _ => Err(error(
                                            &spawn_span,
                                            "E_CONTROL",
                                            "return/break/continue cannot escape spawn block",
                                        )),
                                    }
                                })
                            };
                            if let Some(tok) = parent_cancel {
                                values::with_cancel(&tok, run_child)
                            } else {
                                run_child()
                            }
                        });
                        self.spawned.push(handle);
                        Flow::Normal
                    }
                };
                if !matches!(flow, Flow::Normal) {
                    return Ok(flow);
                }
            }
            Ok(Flow::Normal)
        })();
        env.restore(mark);
        result
    }
    fn eval(
        &mut self,
        expr: &'ast Expr,
        env: &mut Scope<'ast>,
        depth: usize,
    ) -> Result<Value<'ast>, Error> {
        if depth > MAX_DEPTH {
            return Err(error(&expr.span, "E_LIMIT", "evaluation depth exceeded"));
        }
        self.fuel.tick(1, &expr.span)?;
        match &expr.kind {
            ExprKind::Int(v) => Ok(Value::Int(*v)),
            ExprKind::Float(v) => Ok(Value::Float(*v)),
            ExprKind::Bool(v) => Ok(Value::Bool(*v)),
            ExprKind::Str(v) => Ok(Value::Str(Cow::Borrowed(v.as_str()))),
            ExprKind::Var(name) => {
                let value = env.read(name.as_str(), &expr.span)?;
                values::read(value, &mut self.fuel, &expr.span)
            }
            ExprKind::Move(value) => {
                let ExprKind::Var(name) = &value.kind else {
                    return Err(error(&expr.span, "E_MOVE", "move requires a local binding"));
                };
                let moved = env.take(name, &expr.span)?;
                if !matches!(
                    moved,
                    Value::Str(_)
                        | Value::Tensor { .. }
                        | Value::TensorBF16 { .. }
                        | Value::TensorFP16 { .. }
                        | Value::Dyn(_)
                ) {
                    return Err(error(
                        &expr.span,
                        "E_MOVE",
                        "move supports only string and tensor values",
                    ));
                }
                Ok(moved)
            }
            ExprKind::Cast(to, x) => values::cast(to, self.eval(x, env, depth + 1)?, &expr.span),
            ExprKind::Neg(x) => values::negate(self.eval(x, env, depth + 1)?, &expr.span),
            ExprKind::Not(x) => match self.eval(x, env, depth + 1)? {
                Value::Bool(v) => Ok(Value::Bool(!v)),
                _ => Err(error(&expr.span, "E_TYPE", "invalid logical not operand")),
            },
            ExprKind::Call(name, args) => {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(args.len())
                    .map_err(|_| error(&expr.span, "E_ALLOCATION", "argument allocation failed"))?;
                for arg in args {
                    values.push(self.eval(arg, env, depth + 1)?);
                }
                self.call(name, values, depth + 1, &expr.span)
            }
            ExprKind::Match(x, arms) => {
                let v = self.eval(x, env, depth + 1)?;
                let (arm, payload) = values::select(v, &mut self.fuel, &expr.span)?;
                self.call(&arms[arm].1, vec![payload], depth + 1, &expr.span)
            }
            ExprKind::MatchValue(x, arms) => {
                let v = self.eval(x, env, depth + 1)?;
                let mark = env.mark();
                let res = match v {
                    Value::Maybe(Some(val)) => {
                        let arm = arms
                            .iter()
                            .find(|a| matches!(a.pattern, crate::frontend::ValuePattern::Some(_)))
                            .ok_or_else(|| error(&expr.span, "E_EXHAUSTIVE", "missing Some arm"))?;
                        if let crate::frontend::ValuePattern::Some(ref name) = arm.pattern {
                            env.bind(name, Value::Int(val), &arm.span)?;
                        }
                        self.eval(&arm.body, env, depth + 1)
                    }
                    Value::Maybe(None) => {
                        let arm = arms
                            .iter()
                            .find(|a| matches!(a.pattern, crate::frontend::ValuePattern::None))
                            .ok_or_else(|| error(&expr.span, "E_EXHAUSTIVE", "missing None arm"))?;
                        self.eval(&arm.body, env, depth + 1)
                    }
                    Value::Outcome(Ok(val)) => {
                        let arm = arms
                            .iter()
                            .find(|a| matches!(a.pattern, crate::frontend::ValuePattern::Ok(_)))
                            .ok_or_else(|| error(&expr.span, "E_EXHAUSTIVE", "missing Ok arm"))?;
                        if let crate::frontend::ValuePattern::Ok(ref name) = arm.pattern {
                            env.bind(name, Value::Int(val), &arm.span)?;
                        }
                        self.eval(&arm.body, env, depth + 1)
                    }
                    Value::Outcome(Err(code)) => {
                        let arm = arms
                            .iter()
                            .find(|a| matches!(a.pattern, crate::frontend::ValuePattern::Err(_)))
                            .ok_or_else(|| error(&expr.span, "E_EXHAUSTIVE", "missing Err arm"))?;
                        if let crate::frontend::ValuePattern::Err(ref name) = arm.pattern {
                            env.bind(name, Value::Int(code), &arm.span)?;
                        }
                        self.eval(&arm.body, env, depth + 1)
                    }
                    _ => Err(error(
                        &expr.span,
                        "E_TYPE",
                        "match requires Option or Result",
                    )),
                };
                env.restore(mark);
                res
            }
            ExprKind::MatchBits(x, arms) => {
                let Value::Bytes(bytes) = self.eval(x, env, depth + 1)? else {
                    return Err(error(
                        &expr.span,
                        "E_TYPE",
                        "match_bits requires BitSlice / Vec<u8>",
                    ));
                };
                let extract = |bit_off: usize, width: usize| -> Option<i64> {
                    let end = bit_off.checked_add(width)?;
                    if end > bytes.len().saturating_mul(8) || width == 0 || width > 63 {
                        return None;
                    }
                    let mut acc: i64 = 0;
                    for b_idx in bit_off..end {
                        let byte = bytes[b_idx / 8];
                        let shift = 7 - (b_idx % 8);
                        acc = (acc << 1) | (((byte >> shift) & 1) as i64);
                    }
                    Some(acc)
                };
                let mut matched_val = None;
                for arm in arms {
                    let Some(segs) = &arm.segments else {
                        continue;
                    };
                    let mut bit_cursor = 0usize;
                    let mut ok = true;
                    let mut binds: Vec<(&str, Value<'_>)> = Vec::new();
                    for seg in segs {
                        match seg {
                            crate::frontend::BitSegment::Literal { value, bits } => {
                                if extract(bit_cursor, *bits) != Some(*value) {
                                    ok = false;
                                    break;
                                }
                                bit_cursor += *bits;
                            }
                            crate::frontend::BitSegment::Bind { name, bits } => {
                                let Some(val) = extract(bit_cursor, *bits) else {
                                    ok = false;
                                    break;
                                };
                                binds.push((name.as_str(), Value::Int(val)));
                                bit_cursor += *bits;
                            }
                            crate::frontend::BitSegment::TailBytes { name } => {
                                if !bit_cursor.is_multiple_of(8) {
                                    return Err(error(
                                        &arm.span,
                                        "E_PARSE",
                                        ":bytes tail must start on an 8-bit boundary",
                                    ));
                                }
                                let off = (bit_cursor / 8).min(bytes.len());
                                binds.push((
                                    name.as_str(),
                                    Value::Bytes(std::rc::Rc::new(bytes[off..].to_vec())),
                                ));
                            }
                        }
                    }
                    if ok {
                        let mark = env.mark();
                        for (n, v) in binds {
                            env.bind(n, v, &arm.span)?;
                        }
                        let r = self.eval(&arm.body, env, depth + 1);
                        env.restore(mark);
                        matched_val = Some(r?);
                        break;
                    }
                }
                if let Some(v) = matched_val {
                    Ok(v)
                } else {
                    let wild = arms.iter().find(|a| a.segments.is_none()).ok_or_else(|| {
                        error(
                            &expr.span,
                            "E_EXHAUSTIVE",
                            "match_bits requires a wildcard '_' fallback arm",
                        )
                    })?;
                    self.eval(&wild.body, env, depth + 1)
                }
            }
            ExprKind::Data(op, _, args) => {
                let mut values = Vec::new();
                values.try_reserve_exact(args.len()).map_err(|_| {
                    error(
                        &expr.span,
                        "E_ALLOCATION",
                        "nominal argument allocation failed",
                    )
                })?;
                for arg in args {
                    values.push(self.eval(arg, env, depth + 1)?);
                }
                values::data(*op, values, &mut self.fuel, &expr.span)
            }
            ExprKind::Builtin(op, args) => {
                let values = args
                    .iter()
                    .map(|a| self.eval(a, env, depth + 1))
                    .collect::<Result<Vec<_>, _>>()?;
                super::builtins::apply_on(*op, &values, &mut self.fuel, &expr.span, self.worker)
            }
            ExprKind::Tensor(rows) => {
                let cols = rows.first().map_or(0, Vec::len);
                let size = area(rows.len(), cols, &expr.span)?;
                let mut data = allocate(size, &expr.span)?;
                for (r, row) in rows.iter().enumerate() {
                    for (c, cell) in row.iter().enumerate() {
                        if let Value::Float(value) = self.eval(cell, env, depth + 1)? {
                            data[r * cols + c] = value;
                        } else {
                            return Err(error(&cell.span, "E_TYPE", "tensor cell is not f64"));
                        }
                    }
                }
                Ok(Value::Tensor {
                    rows: rows.len(),
                    cols,
                    data,
                })
            }
            ExprKind::Binary(op, left, right) => {
                let a = self.eval(left, env, depth + 1)?;
                let b = self.eval(right, env, depth + 1)?;
                values::binary_on(*op, a, b, &mut self.fuel, &expr.span, self.worker)
            }
        }
    }
}
