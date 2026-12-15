use super::{
    area, error,
    tensor::allocate,
    validate,
    values::{self, Fuel, Value},
    CheckedProgram, Signatures, MAX_DEPTH, MAX_STEPS,
};
use crate::frontend::{Error, Expr, ExprKind, Program, Span, Stmt};
use std::{borrow::Cow, collections::HashMap};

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

struct Machine<'table, 'ast> {
    signatures: &'table Signatures<'ast>,
    derivatives: &'ast HashMap<String, crate::frontend::Function>,
    fuel: Fuel,
    output: String,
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
/// rank-2 f64 (the runtime's tensor representation). Non-finite f64 values
/// are rejected at call time.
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
    /// N02 runtime-shaped tensor (shape validated against data length).
    TensorDyn {
        shape: Vec<usize>,
        data: Vec<f64>,
    },
}

impl CheckedProgram<'_> {
    /// Execute with fresh call frames, work budget and buffered output on each invocation.
    pub fn run(&self) -> Result<String, Error> {
        let mut machine = Machine {
            signatures: &self.signatures,
            derivatives: &self.derivatives,
            fuel: Fuel(MAX_STEPS),
            output: String::new(),
        };
        machine.call("main", Vec::new(), 0, &Span { start: 0, end: 0 })?;
        Ok(machine.output)
    }
    /// Call any checked function with runtime arguments, returning buffered
    /// output (print text). Compile once via [`super::validate`], call many
    /// times: parameters come from `args`, never from source text.
    pub fn call(&self, name: &str, args: &[Arg]) -> Result<String, Error> {
        let span = Span { start: 0, end: 0 };
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            values.push(match arg {
                Arg::F64(x) => {
                    if !x.is_finite() {
                        return Err(error(&span, "E_TYPE", "non-finite f64 argument"));
                    }
                    Value::Float(*x)
                }
                Arg::I64(x) => Value::Int(*x),
                Arg::Bool(b) => Value::Bool(*b),
                Arg::TensorF64 { rows, cols, data } => {
                    let expected = rows
                        .checked_mul(*cols)
                        .ok_or_else(|| error(&span, "E_TYPE", "tensor argument size overflow"))?;
                    if data.len() != expected || data.iter().any(|x| !x.is_finite()) {
                        return Err(error(
                            &span,
                            "E_TYPE",
                            "tensor argument must be finite with rows*cols cells",
                        ));
                    }
                    Value::Tensor {
                        rows: *rows,
                        cols: *cols,
                        data: data.clone(),
                    }
                }
                Arg::TensorDyn { shape, data } => {
                    if data.iter().any(|x| !x.is_finite()) {
                        return Err(error(&span, "E_TYPE", "tensor argument must be finite"));
                    }
                    let expected = shape.iter().try_fold(1usize, |acc, d| acc.checked_mul(*d));
                    match expected {
                        Some(n) if n == data.len() => {}
                        _ => {
                            return Err(error(
                                &span,
                                "E_TYPE",
                                "tensor argument data length must match shape product",
                            ))
                        }
                    }
                    Value::Dyn(super::tensor::TensorData::fresh(
                        shape.clone(),
                        data.clone(),
                        &span,
                    )?)
                }
            });
        }
        let mut machine = Machine {
            signatures: &self.signatures,
            derivatives: &self.derivatives,
            fuel: Fuel(MAX_STEPS),
            output: String::new(),
        };
        machine.call(name, values, 0, &span)?;
        Ok(machine.output)
    }
}

impl<'ast> Machine<'_, 'ast> {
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
                    Stmt::Let(name, annotation, expr) | Stmt::MutLet(name, annotation, expr) => {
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
                if !matches!(moved, Value::Str(_) | Value::Tensor { .. } | Value::Dyn(_)) {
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
                super::builtins::apply(*op, &values, &mut self.fuel, &expr.span)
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
                values::binary(*op, a, b, &mut self.fuel, &expr.span)
            }
        }
    }
}
