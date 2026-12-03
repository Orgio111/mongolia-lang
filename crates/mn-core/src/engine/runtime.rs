use super::{
    area, error,
    tensor::allocate,
    validate,
    values::{self, Fuel, Value},
    CheckedProgram, Signatures, MAX_DEPTH, MAX_STEPS,
};
use crate::frontend::{Error, Expr, ExprKind, Program, Span, Stmt};
use std::{borrow::Cow, collections::HashMap};
struct Machine<'table, 'ast> {
    signatures: &'table Signatures<'ast>,
    derivatives: &'ast HashMap<String, crate::frontend::Function>,
    fuel: Fuel,
    output: String,
}

/// Convenience entry point for callers holding an unchecked AST.
pub fn run(program: &Program) -> Result<String, Error> {
    validate(program)?.run()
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
<<<<<<< HEAD
        self.fuel.tick(1, span)?;
        let function = self
=======
        self.tick(1, span)?;
        let &(_, function) = self
<<<<<<< Updated upstream
=======
>>>>>>> 5eef5308bfb3846067873443bfd2537afb9974fe
>>>>>>> Stashed changes
            .signatures
            .get(name)
            .map(|&(_, f)| f)
            .or_else(|| self.derivatives.get(name))
            .ok_or_else(|| error(span, "E_NAME", "function unavailable"))?;
        let mut env = HashMap::new();
        env.try_reserve(args.len())
            .map_err(|_| error(span, "E_ALLOCATION", "frame allocation failed"))?;
        for ((name, _), value) in function.params.iter().zip(args) {
            env.insert(name.as_str(), value);
        }
        for statement in &function.body {
            self.fuel.tick(1, &function.span)?;
            match statement {
                Stmt::TryLet(name, _, expr) | Stmt::Let(name, _, expr) => {
                    let value = self.eval(expr, &env, depth + 1)?;
                    let value = if matches!(statement, Stmt::TryLet(..)) {
                        match values::propagate(value)? {
                            std::ops::ControlFlow::Continue(v) => v,
                            std::ops::ControlFlow::Break(v) => return Ok(v),
                        }
                    } else {
                        value
                    };
                    env.try_reserve(1).map_err(|_| {
                        error(&expr.span, "E_ALLOCATION", "frame allocation failed")
                    })?;
                    env.insert(name.as_str(), value);
                }
                Stmt::Each(seq, handler) => {
                    let Value::Seq(data) = self.eval(seq, &env, depth + 1)? else {
                        return Err(error(&seq.span, "E_TYPE", "invalid iteration value"));
                    };
                    for &v in data.iter() {
                        self.call(handler, vec![Value::Int(v)], depth + 1, &seq.span)?;
                    }
                }
                Stmt::Return(expr) => {
                    return if let Some(expr) = expr {
                        self.eval(expr, &env, depth + 1)
                    } else {
                        Ok(Value::Unit)
                    }
                }
                Stmt::Expr(expr) => {
                    self.eval(expr, &env, depth + 1)?;
                }
                Stmt::Print(expr) => {
                    let value = self.eval(expr, &env, depth + 1)?;
                    value.print_line(&mut self.output, &expr.span)?;
                }
            }
        }
        Ok(Value::Unit)
    }
    fn eval(
        &mut self,
        expr: &'ast Expr,
        env: &HashMap<&'ast str, Value<'ast>>,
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
                let value = env
                    .get(name.as_str())
                    .ok_or_else(|| error(&expr.span, "E_NAME", "binding unavailable"))?;
                values::read(value, &mut self.fuel, &expr.span)
            }
<<<<<<< HEAD
            ExprKind::Cast(to, x) => values::cast(to, self.eval(x, env, depth + 1)?, &expr.span),
            ExprKind::Neg(x) => values::negate(self.eval(x, env, depth + 1)?, &expr.span),
=======
            ExprKind::Cast(to, x) => {
                use crate::frontend::Type;
                match (to, self.eval(x, env, depth + 1)?) {
                    (Type::I64, v @ Value::Int(_)) | (Type::F64, v @ Value::Float(_)) => Ok(v),
                    (Type::F64, Value::Int(v)) => Ok(Value::Float(v as f64)),
                    (Type::I64, Value::Float(v))
                        if (-9223372036854775808.0..9223372036854775808.0).contains(&v) =>
                    {
                        Ok(Value::Int(v as i64))
                    }
                    (Type::I64, Value::Float(_)) => Err(error(
                        &expr.span,
                        "E_CAST_RANGE",
                        "value outside i64 conversion range",
                    )),
                    _ => Err(error(
                        &expr.span,
                        "E_CAST",
                        "numeric operand required for conversion",
                    )),
                }
            }
            ExprKind::Cast(to, x) => {
                use crate::frontend::Type;
                match (to, self.eval(x, env, depth + 1)?) {
                    (Type::I64, v @ Value::Int(_)) | (Type::F64, v @ Value::Float(_)) => Ok(v),
                    (Type::F64, Value::Int(v)) => Ok(Value::Float(v as f64)),
                    (Type::I64, Value::Float(v))
                        if (-9223372036854775808.0..9223372036854775808.0).contains(&v) =>
                    {
                        Ok(Value::Int(v as i64))
                    }
                    (Type::I64, Value::Float(_)) => Err(error(
                        &expr.span,
                        "E_CAST_RANGE",
                        "value outside i64 conversion range",
                    )),
                    _ => Err(error(
                        &expr.span,
                        "E_CAST",
                        "numeric operand required for conversion",
                    )),
                }
            }
            ExprKind::Neg(value) => match self.eval(value, env, depth + 1)? {
                Value::Int(v) => v
                    .checked_neg()
                    .map(Value::Int)
                    .ok_or_else(|| error(&expr.span, "E_OVERFLOW", "integer negation overflow")),
                Value::Float(v) => Ok(Value::Float(-v)),
                _ => Err(error(&expr.span, "E_TYPE", "invalid negation")),
            },
>>>>>>> 5eef5308bfb3846067873443bfd2537afb9974fe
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
            ExprKind::Data(op, _, x) => values::data(
                *op,
                self.eval(x, env, depth + 1)?,
                &mut self.fuel,
                &expr.span,
            ),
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
