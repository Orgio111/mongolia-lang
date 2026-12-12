use super::{error, tensor, tensor::allocate, MAX_OUTPUT};
use crate::frontend::{Error, Span, Type};
use std::borrow::Cow;
#[derive(Clone, Debug)]
pub(super) enum Value<'ast> {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(Cow<'ast, str>),
    Seq(std::rc::Rc<Vec<i64>>),
    Set(std::rc::Rc<Vec<i64>>),
    Map(std::rc::Rc<Vec<(i64, i64)>>),
    Maybe(Option<i64>),
    Outcome(Result<i64, i64>),
    Nominal(u8, std::rc::Rc<Vec<Value<'ast>>>),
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
        self.write_value(out, span)?;
        append_output(out, "\n", span)
    }
    fn write_value(&self, out: &mut String, span: &Span) -> Result<(), Error> {
        let mut append = |s: &str| append_output(out, s, span);
        match self {
            Self::Int(v) => append(&v.to_string())?,
            Self::Float(v) => append(&format!("{v:?}"))?,
            Self::Bool(v) => append(if *v { "true" } else { "false" })?,
            Self::Str(v) => append(v)?,
            Self::Maybe(x) => match x {
                Some(v) => append(&format!("Some({v})"))?,
                Option::None => append("None")?,
            },
            Self::Outcome(x) => append(&format!("{x:?}"))?,
            Self::Seq(v) | Self::Set(v) => {
                append(if matches!(self, Self::Set(_)) {
                    "{"
                } else {
                    "["
                })?;
                for (i, x) in v.iter().enumerate() {
                    if i > 0 {
                        append(", ")?;
                    }
                    append(&x.to_string())?;
                }
                append(if matches!(self, Self::Set(_)) {
                    "}"
                } else {
                    "]"
                })?;
            }
            Self::Map(v) => {
                append("{")?;
                for (i, (k, x)) in v.iter().enumerate() {
                    if i > 0 {
                        append(", ")?;
                    }
                    append(&format!("{k}: {x}"))?;
                }
                append("}")?;
            }
            Self::Nominal(tag, fields) => {
                append_output(
                    out,
                    match *tag {
                        0 => "Record(",
                        1 => "First(",
                        _ => "Second(",
                    },
                    span,
                )?;
                for (index, value) in fields.iter().enumerate() {
                    if index > 0 {
                        append_output(out, ", ", span)?;
                    }
                    value.write_value(out, span)?;
                }
                append_output(out, ")", span)?;
            }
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
        Ok(())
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
    binary_on(op, a, b, fuel, span, None)
}
pub(super) fn binary_on<'a>(
    op: char,
    a: Value<'a>,
    b: Value<'a>,
    fuel: &mut Fuel,
    span: &Span,
    worker: Option<crate::engine::device::Worker<'_>>,
) -> Result<Value<'a>, Error> {
    if op == '=' {
        return match (a, b) {
            (Value::Int(x), Value::Int(y)) => Ok(Value::Bool(x == y)),
            (Value::Float(x), Value::Float(y)) => Ok(Value::Bool(x == y)),
            (Value::Bool(x), Value::Bool(y)) => Ok(Value::Bool(x == y)),
            (Value::Str(x), Value::Str(y)) => Ok(Value::Bool(x == y)),
            _ => Err(error(span, "E_TYPE", "invalid equality operands")),
        };
    }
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
                if let Some(path) = worker {
                    super::device::compute(path, [5, m, k, n], &a, &b, &mut data, span)?;
                } else {
                    for (left_row, output) in a.chunks_exact(k).zip(data.chunks_exact_mut(n)) {
                        for (&left, right_row) in left_row.iter().zip(b.chunks_exact(n)) {
                            for (cell, &right) in output.iter_mut().zip(right_row) {
                                *cell += left * right;
                            }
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
                if let Some(path) = worker {
                    let opcode = match op {
                        '+' => 1,
                        '-' => 2,
                        '*' => 3,
                        '/' => 4,
                        _ => return Err(error(span, "E_TYPE", "invalid tensor operation")),
                    };
                    super::device::compute(path, [opcode, m, k, k], &a, &b, &mut data, span)?;
                } else {
                    for ((out, x), y) in data.iter_mut().zip(a).zip(b) {
                        *out = float_op(op, x, y);
                    }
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
pub(super) fn data<'a>(
    op: crate::frontend::DataOp,
    values: Vec<Value<'a>>,
    fuel: &mut Fuel,
    span: &Span,
) -> Result<Value<'a>, Error> {
    use crate::frontend::DataOp::*;
    match op {
        Record if !values.is_empty() => Ok(Value::Nominal(0, std::rc::Rc::new(values))),
        First | Second => {
            let [value] = values.as_slice() else {
                return Err(error(
                    span,
                    "E_ARGUMENTS",
                    "enum constructor expects one value",
                ));
            };
            let tag = if matches!(op, First) { 1 } else { 2 };
            Ok(Value::Nominal(tag, std::rc::Rc::new(vec![value.clone()])))
        }
        Payload => match values.as_slice() {
            [Value::Nominal(_, fields)] if fields.len() == 1 => read(&fields[0], fuel, span),
            _ => Err(error(span, "E_TYPE", "invalid nominal payload")),
        },
        Tag => match values.as_slice() {
            [Value::Nominal(1, _)] => Ok(Value::Int(0)),
            [Value::Nominal(2, _)] => Ok(Value::Int(1)),
            _ => Err(error(span, "E_TYPE", "invalid nominal tag")),
        },
        Field(index) => match values.as_slice() {
            [Value::Nominal(0, fields)] => fields
                .get(usize::from(index))
                .ok_or_else(|| error(span, "E_TYPE", "nominal field index out of bounds"))
                .and_then(|value| read(value, fuel, span)),
            _ => Err(error(span, "E_TYPE", "invalid nominal field receiver")),
        },
        _ => Err(error(span, "E_TYPE", "invalid nominal value")),
    }
}

pub(super) fn select<'a>(
    value: Value<'a>,
    fuel: &mut Fuel,
    span: &Span,
) -> Result<(usize, Value<'a>), Error> {
    if let Value::Nominal(tag @ (1 | 2), fields) = value {
        let payload = fields
            .first()
            .ok_or_else(|| error(span, "E_TYPE", "enum payload is missing"))?;
        return Ok((usize::from(tag - 1), read(payload, fuel, span)?));
    }
    Err(error(span, "E_TYPE", "match requires an enum"))
}
pub(super) fn propagate(
    value: Value<'_>,
) -> Result<std::ops::ControlFlow<Value<'_>, Value<'_>>, Error> {
    use std::ops::ControlFlow;
    match value {
        Value::Maybe(Some(x)) | Value::Outcome(Ok(x)) => Ok(ControlFlow::Continue(Value::Int(x))),
        v @ (Value::Maybe(Option::None) | Value::Outcome(Err(_))) => Ok(ControlFlow::Break(v)),
        _ => Err(error(
            &Span::default(),
            "E_TYPE",
            "invalid propagation operand",
        )),
    }
}
