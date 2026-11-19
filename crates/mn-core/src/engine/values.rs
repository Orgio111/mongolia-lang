use super::{error, tensor, tensor::allocate, MAX_OUTPUT};
use crate::frontend::{Error, Span, Type};
use std::borrow::Cow;
#[derive(Clone, Debug)]
pub(super) enum Value<'ast> {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(Cow<'ast, str>),
    Unit,
    Tensor {
        rows: usize,
        cols: usize,
        data: Vec<f64>,
    },
}
/// Append only the bytes that fit the documented output budget. The machine and
/// its partial output are dropped if a print or any later instruction fails.
fn append_output(out: &mut String, text: &str, span: &Span) -> Result<(), Error> {
    if text.len() > MAX_OUTPUT - out.len() {
        return Err(error(span, "E_LIMIT", "output budget exceeded"));
    }
    out.try_reserve(text.len())
        .map_err(|_| error(span, "E_ALLOCATION", "output allocation failed"))?;
    out.push_str(text);
    Ok(())
}

impl Value<'_> {
    pub(super) fn print_line(&self, out: &mut String, span: &Span) -> Result<(), Error> {
        let mut append = |s: &str| append_output(out, s, span);
        match self {
            Self::Int(v) => append(&v.to_string())?,
            Self::Float(v) => append(&format!("{v:?}"))?,
            Self::Bool(v) => append(if *v { "true" } else { "false" })?,
            Self::Str(v) => append(v)?,
            Self::Unit => append("()")?,
            Self::Tensor { cols, data, .. } => {
                append("[")?;
                for (index, row) in data.chunks_exact(*cols).enumerate() {
                    if index != 0 {
                        append(", ")?;
                    }
                    append("[")?;
                    for (index, value) in row.iter().enumerate() {
                        if index != 0 {
                            append(", ")?;
                        }
                        append(&format!("{value:?}"))?;
                    }
                    append("]")?;
                }
                append("]")?;
            }
        }
        append("\n")
    }
}

pub(super) struct Fuel(pub usize);
impl Fuel {
    pub(super) fn tick(&mut self, amount: usize, span: &Span) -> Result<(), Error> {
        self.0 = self
            .0
            .checked_sub(amount)
            .ok_or_else(|| error(span, "E_LIMIT", "execution step budget exceeded"))?;
        Ok(())
    }
}
pub(super) fn read<'a>(
    value: &Value<'a>,
    fuel: &mut Fuel,
    span: &Span,
) -> Result<Value<'a>, Error> {
    match value {
        Value::Tensor { rows, cols, data } => {
            fuel.tick(data.len(), span)?;
            let mut copy = allocate(data.len(), span)?;
            copy.copy_from_slice(data);
            Ok(Value::Tensor {
                rows: *rows,
                cols: *cols,
                data: copy,
            })
        }
        Value::Str(text) => {
            fuel.tick(text.len(), span)?;
            let mut copy = String::new();
            copy.try_reserve(text.len())
                .map_err(|_| error(span, "E_ALLOCATION", "string allocation failed"))?;
            copy.push_str(text);
            Ok(Value::Str(Cow::Owned(copy)))
        }
        other => Ok(other.clone()),
    }
}
pub(super) fn cast<'a>(to: &Type, value: Value<'a>, span: &Span) -> Result<Value<'a>, Error> {
    match (to, value) {
        (Type::I64, v @ Value::Int(_)) | (Type::F64, v @ Value::Float(_)) => Ok(v),
        (Type::F64, Value::Int(v)) => Ok(Value::Float(v as f64)),
        (Type::I64, Value::Float(v))
            if (-9223372036854775808.0..9223372036854775808.0).contains(&v) =>
        {
            Ok(Value::Int(v as i64))
        }
        (Type::I64, Value::Float(_)) => Err(error(
            span,
            "E_CAST_RANGE",
            "value outside i64 conversion range",
        )),
        _ => Err(error(
            span,
            "E_CAST",
            "numeric operand required for conversion",
        )),
    }
}
pub(super) fn negate<'a>(value: Value<'a>, span: &Span) -> Result<Value<'a>, Error> {
    match value {
        Value::Int(v) => v
            .checked_neg()
            .map(Value::Int)
            .ok_or_else(|| error(span, "E_OVERFLOW", "integer negation overflow")),
        Value::Float(v) => Ok(Value::Float(-v)),
        _ => Err(error(span, "E_TYPE", "invalid negation")),
    }
}
pub(super) fn binary<'a>(
    op: char,
    a: Value<'a>,
    b: Value<'a>,
    fuel: &mut Fuel,
    span: &Span,
) -> Result<Value<'a>, Error> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => {
            if op == '/' && y == 0 {
                return Err(error(span, "E_DIV_ZERO", "integer division by zero"));
            }
            let value = match op {
                '+' => x.checked_add(y),
                '-' => x.checked_sub(y),
                '*' => x.checked_mul(y),
                '/' => x.checked_div(y),
                _ => None,
            };
            value
                .map(Value::Int)
                .ok_or_else(|| error(span, "E_OVERFLOW", "integer arithmetic overflow"))
        }
        (Value::Float(x), Value::Float(y)) => Ok(Value::Float(float_op(op, x, y))),
        (
            Value::Tensor {
                rows: m,
                cols: k,
                data: a,
            },
            Value::Tensor {
                rows: j,
                cols: n,
                data: b,
            },
        ) => {
            if op == '@' {
                let size = tensor::product_area((m, k), (j, n), span)?;
                let cost = size
                    .checked_mul(k)
                    .ok_or_else(|| error(span, "E_LIMIT", "matrix work overflow"))?;
                fuel.tick(cost, span)?;
                let mut data = allocate(size, span)?;
                // Update contiguous rows. Each cell still accumulates
                // in increasing contraction-index order, starting at +0.
                for (left_row, output) in a.chunks_exact(k).zip(data.chunks_exact_mut(n)) {
                    for (&left, right_row) in left_row.iter().zip(b.chunks_exact(n)) {
                        for (cell, &right) in output.iter_mut().zip(right_row) {
                            *cell += left * right;
                        }
                    }
                }
                Ok(Value::Tensor {
                    rows: m,
                    cols: n,
                    data,
                })
            } else {
                if m != j || k != n {
                    return Err(error(span, "E_SHAPE", "elementwise shapes differ"));
                }
                fuel.tick(a.len(), span)?;
                let mut data = allocate(a.len(), span)?;
                for ((out, x), y) in data.iter_mut().zip(a).zip(b) {
                    *out = float_op(op, x, y);
                }
                Ok(Value::Tensor {
                    rows: m,
                    cols: k,
                    data,
                })
            }
        }
        _ => Err(error(span, "E_TYPE", "invalid arithmetic operands")),
    }
}
fn float_op(op: char, x: f64, y: f64) -> f64 {
    match op {
        '+' => x + y,
        '-' => x - y,
        '*' => x * y,
        '/' => x / y,
        _ => f64::NAN,
    }
}
