//! Bounded compile-time expression and function evaluator (`comptime` / `компиляцийн`).
use super::{error, Error, Expr, ExprKind, Function, Span, Stmt};
use std::collections::HashMap;

pub const MAX_COMPTIME_STEPS: usize = 10_000;
pub const MAX_COMPTIME_DEPTH: usize = 64;

#[derive(Clone, Debug, PartialEq)]
pub enum ComptimeVal {
    Int(i64),
    Float(f64),
    Bool(bool),
}

impl ComptimeVal {
    pub fn into_expr(self, span: Span) -> Expr {
        let kind = match self {
            Self::Int(v) => ExprKind::Int(v),
            Self::Float(v) => ExprKind::Float(v),
            Self::Bool(v) => ExprKind::Bool(v),
        };
        Expr { kind, span }
    }
}

#[derive(Default)]
pub struct ComptimeEnv {
    pub vars: HashMap<String, ComptimeVal>,
    pub fns: HashMap<String, Function>,
}

fn c_err(span: Span, detail: impl Into<String>) -> Error {
    error(span, "E_COMPTIME", detail)
}

impl ComptimeEnv {
    pub fn eval_expr(&self, expr: &Expr) -> Result<ComptimeVal, Error> {
        let mut steps = 0usize;
        self.eval(expr, &self.vars, &mut steps, 0)
    }

    pub fn eval_i64(&self, expr: &Expr) -> Result<i64, Error> {
        match self.eval_expr(expr)? {
            ComptimeVal::Int(v) => Ok(v),
            other => Err(c_err(
                expr.span,
                format!("expected compile-time integer, found {other:?}"),
            )),
        }
    }

    fn eval(
        &self,
        expr: &Expr,
        env: &HashMap<String, ComptimeVal>,
        steps: &mut usize,
        depth: usize,
    ) -> Result<ComptimeVal, Error> {
        *steps = steps.saturating_add(1);
        if *steps > MAX_COMPTIME_STEPS {
            return Err(c_err(expr.span, "comptime step limit exceeded"));
        }
        if depth > MAX_COMPTIME_DEPTH {
            return Err(c_err(expr.span, "comptime recursion/depth limit exceeded"));
        }
        match &expr.kind {
            ExprKind::Int(v) => Ok(ComptimeVal::Int(*v)),
            ExprKind::Float(v) if v.is_finite() => Ok(ComptimeVal::Float(*v)),
            ExprKind::Float(_) => Err(c_err(expr.span, "non-finite comptime float")),
            ExprKind::Bool(v) => Ok(ComptimeVal::Bool(*v)),
            ExprKind::Var(name) => env
                .get(name)
                .cloned()
                .ok_or_else(|| c_err(expr.span, format!("non-comptime identifier '{name}'"))),
            ExprKind::Neg(inner) => match self.eval(inner, env, steps, depth + 1)? {
                ComptimeVal::Int(v) => v
                    .checked_neg()
                    .map(ComptimeVal::Int)
                    .ok_or_else(|| c_err(expr.span, "comptime integer negation overflow")),
                ComptimeVal::Float(v) => Ok(ComptimeVal::Float(-v)),
                ComptimeVal::Bool(_) => Err(c_err(expr.span, "cannot negate bool in comptime")),
            },
            ExprKind::Not(inner) => match self.eval(inner, env, steps, depth + 1)? {
                ComptimeVal::Bool(v) => Ok(ComptimeVal::Bool(!v)),
                _ => Err(c_err(expr.span, "cannot apply '!' to non-bool in comptime")),
            },
            ExprKind::Binary(op, lhs, rhs) => {
                let l = self.eval(lhs, env, steps, depth + 1)?;
                let r = self.eval(rhs, env, steps, depth + 1)?;
                eval_binary(*op, l, r, expr.span)
            }
            ExprKind::Call(name, args) => {
                let Some(func) = self.fns.get(name) else {
                    return Err(c_err(
                        expr.span,
                        format!("function '{name}' is not declared comptime"),
                    ));
                };
                if args.len() != func.params.len() {
                    return Err(c_err(
                        expr.span,
                        format!(
                            "comptime function '{name}' expects {} args, found {}",
                            func.params.len(),
                            args.len()
                        ),
                    ));
                }
                let mut local = HashMap::new();
                for ((param, _), arg) in func.params.iter().zip(args.iter()) {
                    local.insert(param.clone(), self.eval(arg, env, steps, depth + 1)?);
                }
                match self.eval_block(&func.body, &mut local, steps, depth + 1)? {
                    Some(v) => Ok(v),
                    None => Err(c_err(
                        expr.span,
                        format!("comptime function '{name}' did not return a value"),
                    )),
                }
            }
            _ => Err(c_err(
                expr.span,
                "unsupported expression in comptime context",
            )),
        }
    }

    fn eval_block(
        &self,
        body: &[Stmt],
        env: &mut HashMap<String, ComptimeVal>,
        steps: &mut usize,
        depth: usize,
    ) -> Result<Option<ComptimeVal>, Error> {
        for stmt in body {
            *steps = steps.saturating_add(1);
            if *steps > MAX_COMPTIME_STEPS {
                return Err(c_err(Span::default(), "comptime step limit exceeded"));
            }
            match stmt {
                Stmt::Let(name, _, e) | Stmt::MutLet(name, _, e) => {
                    let v = self.eval(e, env, steps, depth + 1)?;
                    env.insert(name.clone(), v);
                }
                Stmt::PlacedLet { name, expr, .. } => {
                    let v = self.eval(expr, env, steps, depth + 1)?;
                    env.insert(name.clone(), v);
                }
                Stmt::Assign(name, e, span) => {
                    if !env.contains_key(name) {
                        return Err(c_err(*span, format!("undefined comptime var '{name}'")));
                    }
                    let v = self.eval(e, env, steps, depth + 1)?;
                    env.insert(name.clone(), v);
                }
                Stmt::If {
                    condition,
                    then_body,
                    else_body,
                    span,
                } => {
                    let ComptimeVal::Bool(cond) = self.eval(condition, env, steps, depth + 1)?
                    else {
                        return Err(c_err(*span, "comptime if condition must be bool"));
                    };
                    let chosen = if cond {
                        Some(then_body.as_slice())
                    } else {
                        else_body.as_deref()
                    };
                    if let Some(stmts) = chosen {
                        if let Some(ret) = self.eval_block(stmts, env, steps, depth + 1)? {
                            return Ok(Some(ret));
                        }
                    }
                }
                Stmt::While {
                    condition,
                    body,
                    span,
                } => loop {
                    *steps = steps.saturating_add(1);
                    if *steps > MAX_COMPTIME_STEPS {
                        return Err(c_err(*span, "comptime step limit exceeded"));
                    }
                    let ComptimeVal::Bool(cond) = self.eval(condition, env, steps, depth + 1)?
                    else {
                        return Err(c_err(*span, "comptime while condition must be bool"));
                    };
                    if !cond {
                        break;
                    }
                    if let Some(ret) = self.eval_block(body, env, steps, depth + 1)? {
                        return Ok(Some(ret));
                    }
                },
                Stmt::Return(Some(e)) => {
                    return Ok(Some(self.eval(e, env, steps, depth + 1)?));
                }
                Stmt::Return(None) => return Ok(None),
                Stmt::Expr(e) => {
                    let _ = self.eval(e, env, steps, depth + 1)?;
                }
                _ => {
                    return Err(c_err(
                        Span::default(),
                        "unsupported statement inside comptime function",
                    ))
                }
            }
        }
        Ok(None)
    }
}

fn eval_binary(op: char, l: ComptimeVal, r: ComptimeVal, span: Span) -> Result<ComptimeVal, Error> {
    match (l, r) {
        (ComptimeVal::Int(a), ComptimeVal::Int(b)) => match op {
            '+' => a
                .checked_add(b)
                .map(ComptimeVal::Int)
                .ok_or_else(|| c_err(span, "comptime integer addition overflow")),
            '-' => a
                .checked_sub(b)
                .map(ComptimeVal::Int)
                .ok_or_else(|| c_err(span, "comptime integer subtraction overflow")),
            '*' => a
                .checked_mul(b)
                .map(ComptimeVal::Int)
                .ok_or_else(|| c_err(span, "comptime integer multiplication overflow")),
            '/' => {
                if b == 0 {
                    Err(c_err(span, "comptime division by zero"))
                } else {
                    a.checked_div(b)
                        .map(ComptimeVal::Int)
                        .ok_or_else(|| c_err(span, "comptime integer division overflow"))
                }
            }
            '=' => Ok(ComptimeVal::Bool(a == b)),
            'n' => Ok(ComptimeVal::Bool(a != b)),
            '<' => Ok(ComptimeVal::Bool(a < b)),
            'l' => Ok(ComptimeVal::Bool(a <= b)),
            '>' => Ok(ComptimeVal::Bool(a > b)),
            'g' => Ok(ComptimeVal::Bool(a >= b)),
            _ => Err(c_err(span, format!("unsupported comptime op '{op}'"))),
        },
        (ComptimeVal::Float(a), ComptimeVal::Float(b)) => {
            let v = match op {
                '+' => a + b,
                '-' => a - b,
                '*' => a * b,
                '/' => a / b,
                '=' => return Ok(ComptimeVal::Bool(a == b)),
                'n' => return Ok(ComptimeVal::Bool(a != b)),
                '<' => return Ok(ComptimeVal::Bool(a < b)),
                'l' => return Ok(ComptimeVal::Bool(a <= b)),
                '>' => return Ok(ComptimeVal::Bool(a > b)),
                'g' => return Ok(ComptimeVal::Bool(a >= b)),
                _ => return Err(c_err(span, format!("unsupported comptime op '{op}'"))),
            };
            if v.is_finite() {
                Ok(ComptimeVal::Float(v))
            } else {
                Err(c_err(span, "non-finite comptime float result"))
            }
        }
        (ComptimeVal::Bool(a), ComptimeVal::Bool(b)) => match op {
            '&' => Ok(ComptimeVal::Bool(a && b)),
            '|' => Ok(ComptimeVal::Bool(a || b)),
            '=' => Ok(ComptimeVal::Bool(a == b)),
            'n' => Ok(ComptimeVal::Bool(a != b)),
            _ => Err(c_err(span, format!("unsupported comptime bool op '{op}'"))),
        },
        _ => Err(c_err(
            span,
            "mismatched operand types in comptime expression",
        )),
    }
}
