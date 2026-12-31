use super::{
    error, tensor,
    tensor::{allocate, allocate_bf16, allocate_fp16},
    MAX_OUTPUT,
};
use crate::frontend::{Error, Span, Type};
use std::borrow::Cow;
#[derive(Clone, Debug)]
pub(super) enum Value<'ast> {
    Int(i64),
    I8(i8),
    I16(i16),
    I32(i32),
    Float(f64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    F16(u16),
    F32(f32),
    BF16(u16),
    Bool(bool),
    Str(Cow<'ast, str>),
    Seq(std::rc::Rc<Vec<i64>>),
    Bytes(std::rc::Rc<Vec<u8>>),
    StrMap(std::rc::Rc<Vec<(std::rc::Rc<str>, i64)>>),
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
    /// BF16 tensor (static shape, rank-2).
    TensorBF16 {
        rows: usize,
        cols: usize,
        data: Vec<u16>,
    },
    /// FP16 tensor (static shape, rank-2).
    TensorFP16 {
        rows: usize,
        cols: usize,
        data: Vec<u16>,
    },
    /// N02/N03 runtime-shaped tensor (rank 1..=4) with shared-buffer views.
    Dyn(tensor::TensorData),
    /// Explicit memory allocator handle: 0=stack, 1=arena, 2=heap, 3=gpu, 4=ram.
    Allocator(u8),
    /// FP8 E4M3 quantized scalar.
    F8E4M3(u8),
    /// Signed 4-bit integer quantized scalar (-8..=7).
    I4(i8),
    /// Balanced ternary scalar (-1, 0, +1).
    Trit(i8),
    /// Fixed-lane SIMD f64 vector.
    Simd(Vec<f64>),
    /// Thread-safe bounded i64 channel for structured concurrency.
    Channel(
        std::sync::Arc<(
            std::sync::Mutex<std::collections::VecDeque<i64>>,
            std::sync::Condvar,
            std::sync::atomic::AtomicBool,
        )>,
    ),
    #[cfg(all(unix, target_endian = "little"))]
    Cuda(std::rc::Rc<super::machine::cuda::Buffer>, bool),
}

pub(super) type SharedChannel = std::sync::Arc<(
    std::sync::Mutex<std::collections::VecDeque<i64>>,
    std::sync::Condvar,
    std::sync::atomic::AtomicBool,
)>;

#[derive(Clone, Debug)]
pub(super) enum OwnedTensorData {
    F64 {
        shape: Vec<usize>,
        strides: Vec<usize>,
        offset: usize,
        buffer: Vec<f64>,
    },
    BF16 {
        shape: Vec<usize>,
        strides: Vec<usize>,
        offset: usize,
        buffer: Vec<u16>,
    },
    FP16 {
        shape: Vec<usize>,
        strides: Vec<usize>,
        offset: usize,
        buffer: Vec<u16>,
    },
}

/// Deeply owned `Send + 'static` snapshot of a [`Value`] used to pass captured
/// bindings across real OS threads in `spawn` / `ажил` blocks while sharing live
/// [`Value::Channel`] `Arc` handles.
#[derive(Clone, Debug)]
pub(super) enum OwnedValue {
    Int(i64),
    I8(i8),
    I16(i16),
    I32(i32),
    Float(f64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    F16(u16),
    F32(f32),
    BF16(u16),
    Bool(bool),
    Str(String),
    Seq(Vec<i64>),
    Bytes(Vec<u8>),
    StrMap(Vec<(String, i64)>),
    Set(Vec<i64>),
    Map(Vec<(i64, i64)>),
    Maybe(Option<i64>),
    Outcome(Result<i64, i64>),
    Nominal(u8, Vec<OwnedValue>),
    Unit,
    Tensor {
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
    Dyn(OwnedTensorData),
    Allocator(u8),
    F8E4M3(u8),
    I4(i8),
    Trit(i8),
    Simd(Vec<f64>),
    Channel(SharedChannel),
}

impl<'ast> Value<'ast> {
    pub(super) fn to_owned_send(&self, span: &Span) -> Result<OwnedValue, Error> {
        Ok(match self {
            Value::Int(v) => OwnedValue::Int(*v),
            Value::I8(v) => OwnedValue::I8(*v),
            Value::I16(v) => OwnedValue::I16(*v),
            Value::I32(v) => OwnedValue::I32(*v),
            Value::Float(v) => OwnedValue::Float(*v),
            Value::U8(v) => OwnedValue::U8(*v),
            Value::U16(v) => OwnedValue::U16(*v),
            Value::U32(v) => OwnedValue::U32(*v),
            Value::U64(v) => OwnedValue::U64(*v),
            Value::F16(v) => OwnedValue::F16(*v),
            Value::F32(v) => OwnedValue::F32(*v),
            Value::BF16(v) => OwnedValue::BF16(*v),
            Value::Bool(v) => OwnedValue::Bool(*v),
            Value::Str(s) => OwnedValue::Str(s.as_ref().to_owned()),
            Value::Seq(v) => OwnedValue::Seq((**v).clone()),
            Value::Bytes(v) => OwnedValue::Bytes((**v).clone()),
            Value::StrMap(v) => OwnedValue::StrMap(
                v.iter()
                    .map(|(k, val)| (k.as_ref().to_owned(), *val))
                    .collect(),
            ),
            Value::Set(v) => OwnedValue::Set((**v).clone()),
            Value::Map(v) => OwnedValue::Map((**v).clone()),
            Value::Maybe(v) => OwnedValue::Maybe(*v),
            Value::Outcome(v) => OwnedValue::Outcome(*v),
            Value::Nominal(tag, fields) => OwnedValue::Nominal(
                *tag,
                fields
                    .iter()
                    .map(|f| f.to_owned_send(span))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            Value::Unit => OwnedValue::Unit,
            Value::Tensor { rows, cols, data } => OwnedValue::Tensor {
                rows: *rows,
                cols: *cols,
                data: data.clone(),
            },
            Value::TensorBF16 { rows, cols, data } => OwnedValue::TensorBF16 {
                rows: *rows,
                cols: *cols,
                data: data.clone(),
            },
            Value::TensorFP16 { rows, cols, data } => OwnedValue::TensorFP16 {
                rows: *rows,
                cols: *cols,
                data: data.clone(),
            },
            Value::Dyn(td) => OwnedValue::Dyn(match td {
                tensor::TensorData::F64 {
                    shape,
                    strides,
                    offset,
                    buffer,
                } => OwnedTensorData::F64 {
                    shape: shape.clone(),
                    strides: strides.clone(),
                    offset: *offset,
                    buffer: (**buffer).clone(),
                },
                tensor::TensorData::BF16 {
                    shape,
                    strides,
                    offset,
                    buffer,
                } => OwnedTensorData::BF16 {
                    shape: shape.clone(),
                    strides: strides.clone(),
                    offset: *offset,
                    buffer: (**buffer).clone(),
                },
                tensor::TensorData::FP16 {
                    shape,
                    strides,
                    offset,
                    buffer,
                } => OwnedTensorData::FP16 {
                    shape: shape.clone(),
                    strides: strides.clone(),
                    offset: *offset,
                    buffer: (**buffer).clone(),
                },
            }),
            Value::Allocator(a) => OwnedValue::Allocator(*a),
            Value::F8E4M3(v) => OwnedValue::F8E4M3(*v),
            Value::I4(v) => OwnedValue::I4(*v),
            Value::Trit(v) => OwnedValue::Trit(*v),
            Value::Simd(v) => OwnedValue::Simd(v.clone()),
            Value::Channel(arc) => OwnedValue::Channel(std::sync::Arc::clone(arc)),
            #[cfg(all(unix, target_endian = "little"))]
            Value::Cuda(..) => {
                return Err(error(
                    span,
                    "E_CUDA",
                    "CUDA buffer cannot cross spawn thread boundary",
                ))
            }
        })
    }
}

impl OwnedValue {
    pub(super) fn into_value<'ast>(self) -> Value<'ast> {
        match self {
            OwnedValue::Int(v) => Value::Int(v),
            OwnedValue::I8(v) => Value::I8(v),
            OwnedValue::I16(v) => Value::I16(v),
            OwnedValue::I32(v) => Value::I32(v),
            OwnedValue::Float(v) => Value::Float(v),
            OwnedValue::U8(v) => Value::U8(v),
            OwnedValue::U16(v) => Value::U16(v),
            OwnedValue::U32(v) => Value::U32(v),
            OwnedValue::U64(v) => Value::U64(v),
            OwnedValue::F16(v) => Value::F16(v),
            OwnedValue::F32(v) => Value::F32(v),
            OwnedValue::BF16(v) => Value::BF16(v),
            OwnedValue::Bool(v) => Value::Bool(v),
            OwnedValue::Str(s) => Value::Str(Cow::Owned(s)),
            OwnedValue::Seq(v) => Value::Seq(std::rc::Rc::new(v)),
            OwnedValue::Bytes(v) => Value::Bytes(std::rc::Rc::new(v)),
            OwnedValue::StrMap(v) => Value::StrMap(std::rc::Rc::new(
                v.into_iter()
                    .map(|(k, val)| (std::rc::Rc::from(k.as_str()), val))
                    .collect(),
            )),
            OwnedValue::Set(v) => Value::Set(std::rc::Rc::new(v)),
            OwnedValue::Map(v) => Value::Map(std::rc::Rc::new(v)),
            OwnedValue::Maybe(v) => Value::Maybe(v),
            OwnedValue::Outcome(v) => Value::Outcome(v),
            OwnedValue::Nominal(tag, fields) => Value::Nominal(
                tag,
                std::rc::Rc::new(fields.into_iter().map(OwnedValue::into_value).collect()),
            ),
            OwnedValue::Unit => Value::Unit,
            OwnedValue::Tensor { rows, cols, data } => Value::Tensor { rows, cols, data },
            OwnedValue::TensorBF16 { rows, cols, data } => Value::TensorBF16 { rows, cols, data },
            OwnedValue::TensorFP16 { rows, cols, data } => Value::TensorFP16 { rows, cols, data },
            OwnedValue::Dyn(td) => Value::Dyn(match td {
                OwnedTensorData::F64 {
                    shape,
                    strides,
                    offset,
                    buffer,
                } => tensor::TensorData::F64 {
                    shape,
                    strides,
                    offset,
                    buffer: std::rc::Rc::new(buffer),
                },
                OwnedTensorData::BF16 {
                    shape,
                    strides,
                    offset,
                    buffer,
                } => tensor::TensorData::BF16 {
                    shape,
                    strides,
                    offset,
                    buffer: std::rc::Rc::new(buffer),
                },
                OwnedTensorData::FP16 {
                    shape,
                    strides,
                    offset,
                    buffer,
                } => tensor::TensorData::FP16 {
                    shape,
                    strides,
                    offset,
                    buffer: std::rc::Rc::new(buffer),
                },
            }),
            OwnedValue::Allocator(a) => Value::Allocator(a),
            OwnedValue::F8E4M3(v) => Value::F8E4M3(v),
            OwnedValue::I4(v) => Value::I4(v),
            OwnedValue::Trit(v) => Value::Trit(v),
            OwnedValue::Simd(v) => Value::Simd(v),
            OwnedValue::Channel(arc) => Value::Channel(arc),
        }
    }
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

pub(super) fn f8_e4m3_from_f64(val: f64) -> u8 {
    if val.is_nan() {
        return 0x7F;
    }
    let sign: u8 = if val.is_sign_negative() { 0x80 } else { 0 };
    let abs = val.abs();
    if abs == 0.0 {
        return sign;
    }
    if abs >= 448.0 {
        return sign | 0x7E; // max finite E4M3 (exp=15, mant=6 => 448.0)
    }
    if abs < 0.015625 {
        let mant = ((abs / 0.001953125).round() as i32).clamp(0, 7) as u8;
        return sign | mant;
    }
    let exp_unbiased = abs.log2().floor() as i32;
    let exp_biased = (exp_unbiased + 7).clamp(1, 15);
    let scale = 2.0_f64.powi(exp_biased - 7);
    let frac = (abs / scale - 1.0) * 8.0;
    let mant = (frac.round() as i32).clamp(0, 7) as u8;
    let mut e = exp_biased as u8;
    let mut m = mant;
    if frac.round() >= 8.0 {
        m = 0;
        e = (e + 1).min(15);
    }
    if e == 15 && m == 7 {
        m = 6;
    }
    sign | (e << 3) | m
}

pub(super) fn f64_from_f8_e4m3(bits: u8) -> f64 {
    let sign = if (bits & 0x80) != 0 { -1.0 } else { 1.0 };
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;
    if exp == 0 {
        return sign * (mant as f64) * 2.0_f64.powi(-9);
    }
    if exp == 15 && mant == 7 {
        return f64::NAN;
    }
    sign * (1.0 + (mant as f64) / 8.0) * 2.0_f64.powi(exp as i32 - 7)
}

impl Value<'_> {
    pub(super) fn print_line(&self, out: &mut String, span: &Span) -> Result<(), Error> {
        self.write_value(out, span)?;
        append_output(out, "\n", span)
    }
    fn write_value(&self, out: &mut String, span: &Span) -> Result<(), Error> {
        let mut append = |s: &str| append_output(out, s, span);
        match self {
            #[cfg(all(unix, target_endian = "little"))]
            Self::Cuda(..) => return Err(error(span, "E_CUDA", "tensor requires materialization")),
            Self::Allocator(kind) => {
                let label = match kind {
                    0 => "Allocator(stack)",
                    1 => "Allocator(arena)",
                    2 => "Allocator(heap)",
                    3 => "Allocator(gpu)",
                    _ => "Allocator(ram)",
                };
                append(label)?
            }
            Self::F8E4M3(b) => append(&format!("{:?}", f64_from_f8_e4m3(*b)))?,
            Self::I4(v) => append(&v.to_string())?,
            Self::Trit(v) => append(&v.to_string())?,
            Self::Simd(lanes) => {
                append("SIMD[")?;
                for (i, x) in lanes.iter().enumerate() {
                    if i > 0 {
                        append(", ")?;
                    }
                    append(&format!("{x:?}"))?;
                }
                append("]")?;
            }
            Self::Channel(_) => append("Channel(i64)")?,
            Self::Int(v) => append(&v.to_string())?,
            Self::I8(v) => append(&v.to_string())?,
            Self::I16(v) => append(&v.to_string())?,
            Self::I32(v) => append(&v.to_string())?,
            Self::Float(v) => append(&format!("{v:?}"))?,
            Self::U8(v) => append(&v.to_string())?,
            Self::U16(v) => append(&v.to_string())?,
            Self::U32(v) => append(&v.to_string())?,
            Self::U64(v) => append(&v.to_string())?,
            Self::F16(v) => append(&format!("{:?}", f32_from_f16(*v)))?,
            Self::F32(v) => append(&format!("{v:?}"))?,
            Self::BF16(v) => append(&format!("{:?}", f32_from_bf16(*v)))?,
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
            Self::Bytes(v) => append(&format!("{v:?}"))?,
            Self::StrMap(v) => {
                append("{")?;
                for (i, (k, x)) in v.iter().enumerate() {
                    if i > 0 {
                        append(", ")?;
                    }
                    append(&format!("{k:?}: {x}"))?;
                }
                append("}")?;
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
            Self::TensorBF16 { cols, data, .. } => {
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
                        append(&format!("{:?}", f32_from_bf16(*value)))?;
                    }
                    append("]")?;
                }
                append("]")?;
            }
            Self::TensorFP16 { cols, data, .. } => {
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
                        append(&format!("{:?}", f32_from_f16(*value)))?;
                    }
                    append("]")?;
                }
                append("]")?;
            }
            Self::Dyn(t) => {
                // Nested brackets by rank; rank 1 prints flat [..].
                fn fmt_t(
                    out: &mut String,
                    t: &tensor::TensorData,
                    span: &Span,
                ) -> Result<(), Error> {
                    let shape = t.shape();
                    fn flat_f64(
                        t: &tensor::TensorData,
                        off: usize,
                        axis: usize,
                    ) -> Result<String, Error> {
                        let dim = t.shape()[axis];
                        let stride = t.strides()[axis];
                        let mut inner = String::new();
                        for i in 0..dim {
                            if i > 0 {
                                inner.push_str(", ");
                            }
                            if axis + 1 == t.shape().len() {
                                let idx = off + i * stride;
                                match t {
                                    tensor::TensorData::F64 { buffer, .. } => {
                                        inner.push_str(&format!("{:?}", buffer[idx]));
                                    }
                                    _ => {
                                        return Err(error(
                                            crate::engine::tensor::span_none_ref(),
                                            "E_TYPE",
                                            "expected f64 tensor",
                                        ))
                                    }
                                }
                            } else {
                                inner.push_str(&flat_f64(t, off + i * stride, axis + 1)?);
                            }
                        }
                        Ok(format!("[{inner}]"))
                    }
                    let text = if shape.is_empty() {
                        match t {
                            tensor::TensorData::F64 { .. } => {
                                format!("{:?}", t.get_f64(t.offset(), span).unwrap_or(0.0))
                            }
                            tensor::TensorData::BF16 { .. } => {
                                format!("{:?}", t.get_bf16(t.offset(), span).unwrap_or(0))
                            }
                            tensor::TensorData::FP16 { .. } => {
                                format!("{:?}", t.get_fp16(t.offset(), span).unwrap_or(0))
                            }
                        }
                    } else {
                        match t {
                            tensor::TensorData::F64 { .. } => flat_f64(t, t.offset(), 0)?,
                            _ => {
                                return Err(error(
                                    crate::engine::tensor::span_none_ref(),
                                    "E_TYPE",
                                    "tensor print only supports f64",
                                ))
                            }
                        }
                    };
                    append_output(out, &text, span)
                }
                fmt_t(out, t, span)?;
            }
        }
        Ok(())
    }
}

/// Cooperative, thread-safe cancellation and wall-clock deadline token (VXN-091).
#[derive(Clone)]
pub struct CancelToken {
    cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
    deadline: Option<std::time::Instant>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self {
            cancelled: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            deadline: None,
        }
    }

    pub fn with_deadline(deadline: std::time::Instant) -> Self {
        Self {
            cancelled: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            deadline: Some(deadline),
        }
    }

    pub fn with_timeout(duration: std::time::Duration) -> Self {
        Self::with_deadline(std::time::Instant::now() + duration)
    }

    pub fn cancel(&self) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub fn check(&self, span: &Span) -> Result<(), Error> {
        if self.is_cancelled() {
            return Err(error(span, "E_CANCELLED", "execution cancelled"));
        }
        if let Some(dl) = self.deadline {
            if std::time::Instant::now() >= dl {
                return Err(error(span, "E_TIMEOUT", "execution deadline exceeded"));
            }
        }
        Ok(())
    }
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

thread_local! {
    static ACTIVE_CANCEL: std::cell::RefCell<Option<CancelToken>> = const { std::cell::RefCell::new(None) };
}

/// Bind `token` for the current execution scope and unconditionally restore on drop.
pub fn with_cancel<T>(token: &CancelToken, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<CancelToken>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE_CANCEL.set(self.0.take());
        }
    }
    let _g = Restore(ACTIVE_CANCEL.replace(Some(token.clone())));
    f()
}

pub(crate) fn current_cancel_token() -> Option<CancelToken> {
    ACTIVE_CANCEL.with_borrow(Clone::clone)
}

pub(crate) fn active_cancel_check(span: &Span) -> Result<(), Error> {
    ACTIVE_CANCEL.with_borrow(|c| match c {
        Some(tok) => tok.check(span),
        None => Ok(()),
    })
}

pub(super) struct Fuel(pub usize);
impl Fuel {
    pub(super) fn tick(&mut self, amount: usize, span: &Span) -> Result<(), Error> {
        active_cancel_check(span)?;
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
        Value::TensorBF16 { rows, cols, data } => {
            fuel.tick(data.len(), span)?;
            let mut copy = allocate_bf16(data.len(), span)?;
            copy.copy_from_slice(data);
            Ok(Value::TensorBF16 {
                rows: *rows,
                cols: *cols,
                data: copy,
            })
        }
        Value::TensorFP16 { rows, cols, data } => {
            fuel.tick(data.len(), span)?;
            let mut copy = allocate_fp16(data.len(), span)?;
            copy.copy_from_slice(data);
            Ok(Value::TensorFP16 {
                rows: *rows,
                cols: *cols,
                data: copy,
            })
        }
        Value::Dyn(t) => {
            // Reading a dyn tensor materializes a dense copy (charged by
            // elements); views are not shared across reads.
            fuel.tick(t.elements(), span)?;
            let dense = t.to_dense_f64(span)?;
            Ok(Value::Dyn(tensor::TensorData::fresh_f64(
                t.shape().to_vec(),
                dense,
                span,
            )?))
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
    // Identity casts
    match (to, &value) {
        (Type::I8, Value::I8(_))
        | (Type::I16, Value::I16(_))
        | (Type::I32, Value::I32(_))
        | (Type::I64, Value::Int(_))
        | (Type::F64, Value::Float(_))
        | (Type::U8, Value::U8(_))
        | (Type::U16, Value::U16(_))
        | (Type::U32, Value::U32(_))
        | (Type::U64, Value::U64(_))
        | (Type::F16, Value::F16(_))
        | (Type::F32, Value::F32(_))
        | (Type::BF16, Value::BF16(_))
        | (Type::F8E4M3, Value::F8E4M3(_))
        | (Type::I4, Value::I4(_))
        | (Type::Trit, Value::Trit(_)) => return Ok(value),
        _ => {}
    }
    match (to, value) {
        (Type::F8E4M3, Value::Float(v)) => Ok(Value::F8E4M3(f8_e4m3_from_f64(v))),
        (Type::F8E4M3, Value::Int(v)) => Ok(Value::F8E4M3(f8_e4m3_from_f64(v as f64))),
        (Type::F8E4M3, Value::F32(v)) => Ok(Value::F8E4M3(f8_e4m3_from_f64(v as f64))),
        (Type::F64, Value::F8E4M3(b)) => Ok(Value::Float(f64_from_f8_e4m3(b))),
        (Type::F32, Value::F8E4M3(b)) => Ok(Value::F32(f64_from_f8_e4m3(b) as f32)),
        (Type::I4, Value::Int(v)) if (-8..=7).contains(&v) => Ok(Value::I4(v as i8)),
        (Type::I4, Value::Float(v)) if v.is_finite() => {
            Ok(Value::I4((v.round() as i64).clamp(-8, 7) as i8))
        }
        (Type::I64, Value::I4(v)) => Ok(Value::Int(v as i64)),
        (Type::F64, Value::I4(v)) => Ok(Value::Float(v as f64)),
        (Type::Trit, Value::Int(v)) => Ok(Value::Trit(v.signum() as i8)),
        (Type::Trit, Value::Float(v)) if v.is_finite() => {
            let t = if v > 0.0 {
                1
            } else if v < 0.0 {
                -1
            } else {
                0
            };
            Ok(Value::Trit(t))
        }
        (Type::I64, Value::Trit(v)) => Ok(Value::Int(v as i64)),
        (Type::F64, Value::Trit(v)) => Ok(Value::Float(v as f64)),
        (Type::F64, Value::Int(v)) => Ok(Value::Float(v as f64)),
        (Type::F32, Value::Int(v)) => Ok(Value::F32(v as f32)),
        (Type::F32, Value::Float(v)) => Ok(Value::F32(v as f32)),
        (Type::F64, Value::F32(v)) => Ok(Value::Float(v as f64)),
        (Type::BF16, Value::Float(v)) => Ok(Value::BF16(bf16_from_f32(v as f32))),
        (Type::BF16, Value::F32(v)) => Ok(Value::BF16(bf16_from_f32(v))),
        (Type::F32, Value::BF16(v)) => Ok(Value::F32(f32_from_bf16(v))),
        (Type::F64, Value::BF16(v)) => Ok(Value::Float(f32_from_bf16(v) as f64)),
        (Type::F16, Value::Float(v)) => Ok(Value::F16(f16_from_f32(v as f32))),
        (Type::F16, Value::F32(v)) => Ok(Value::F16(f16_from_f32(v))),
        (Type::F32, Value::F16(v)) => Ok(Value::F32(f32_from_f16(v))),
        (Type::F64, Value::F16(v)) => Ok(Value::Float(f32_from_f16(v) as f64)),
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
        (Type::I8, Value::Int(v)) if (-128..=127).contains(&v) => Ok(Value::I8(v as i8)),
        (Type::I16, Value::Int(v)) if (-32768..=32767).contains(&v) => Ok(Value::I16(v as i16)),
        (Type::I32, Value::Int(v)) if (i32::MIN as i64..=i32::MAX as i64).contains(&v) => {
            Ok(Value::I32(v as i32))
        }
        (Type::U8, Value::Int(v)) if (0..=255).contains(&v) => Ok(Value::U8(v as u8)),
        (Type::U16, Value::Int(v)) if (0..=65535).contains(&v) => Ok(Value::U16(v as u16)),
        (Type::U32, Value::Int(v)) if v >= 0 && v <= u32::MAX as i64 => Ok(Value::U32(v as u32)),
        (Type::U64, Value::Int(v)) if v >= 0 => Ok(Value::U64(v as u64)),
        (Type::I64, Value::U64(v)) if v <= i64::MAX as u64 => Ok(Value::Int(v as i64)),
        (Type::I64, Value::U32(v)) => Ok(Value::Int(v as i64)),
        (Type::I64, Value::U16(v)) => Ok(Value::Int(v as i64)),
        (Type::I64, Value::U8(v)) => Ok(Value::Int(v as i64)),
        (Type::U8, Value::U16(v)) if v <= u8::MAX as u16 => Ok(Value::U8(v as u8)),
        (Type::U8, Value::U32(v)) if v <= u8::MAX as u32 => Ok(Value::U8(v as u8)),
        (Type::U8, Value::U64(v)) if v <= u8::MAX as u64 => Ok(Value::U8(v as u8)),
        (Type::U16, Value::U32(v)) if v <= u16::MAX as u32 => Ok(Value::U16(v as u16)),
        (Type::U16, Value::U64(v)) if v <= u16::MAX as u64 => Ok(Value::U16(v as u16)),
        (Type::U32, Value::U64(v)) if v <= u32::MAX as u64 => Ok(Value::U32(v as u32)),
        (Type::I8, Value::U8(v)) if v <= 127 => Ok(Value::I8(v as i8)),
        (Type::I8, Value::U16(v)) if v <= 127 => Ok(Value::I8(v as i8)),
        (Type::I8, Value::U32(v)) if v <= 127 => Ok(Value::I8(v as i8)),
        (Type::I8, Value::U64(v)) if v <= 127 => Ok(Value::I8(v as i8)),
        (Type::I16, Value::U8(v)) => Ok(Value::I16(v as i16)),
        (Type::I16, Value::U16(v)) if v <= 32767 => Ok(Value::I16(v as i16)),
        (Type::I16, Value::U32(v)) if v <= 32767 => Ok(Value::I16(v as i16)),
        (Type::I16, Value::U64(v)) if v <= 32767 => Ok(Value::I16(v as i16)),
        (Type::I32, Value::U8(v)) => Ok(Value::I32(v as i32)),
        (Type::I32, Value::U16(v)) => Ok(Value::I32(v as i32)),
        (Type::I32, Value::U32(v)) if v <= i32::MAX as u32 => Ok(Value::I32(v as i32)),
        (Type::I32, Value::U64(v)) if v <= i32::MAX as u64 => Ok(Value::I32(v as i32)),
        (Type::I8, Value::Float(v)) if v.is_finite() && (-128.0..128.0).contains(&v) => {
            Ok(Value::I8(v as i8))
        }
        (Type::I16, Value::Float(v)) if v.is_finite() && (-32768.0..32768.0).contains(&v) => {
            Ok(Value::I16(v as i16))
        }
        (Type::I32, Value::Float(v))
            if v.is_finite() && (-2147483648.0..2147483648.0).contains(&v) =>
        {
            Ok(Value::I32(v as i32))
        }
        (Type::U8, Value::Float(v)) if v.is_finite() && (0.0..256.0).contains(&v) => {
            Ok(Value::U8(v as u8))
        }
        (Type::U16, Value::Float(v)) if v.is_finite() && (0.0..65536.0).contains(&v) => {
            Ok(Value::U16(v as u16))
        }
        (Type::U32, Value::Float(v)) if v.is_finite() && (0.0..4294967296.0).contains(&v) => {
            Ok(Value::U32(v as u32))
        }
        (Type::U64, Value::Float(v))
            if v.is_finite() && (0.0..18446744073709551616.0).contains(&v) =>
        {
            Ok(Value::U64(v as u64))
        }
        (Type::I8, Value::F32(v)) if v.is_finite() && (-128.0..128.0).contains(&v) => {
            Ok(Value::I8(v as i8))
        }
        (Type::I16, Value::F32(v)) if v.is_finite() && (-32768.0..32768.0).contains(&v) => {
            Ok(Value::I16(v as i16))
        }
        (Type::I32, Value::F32(v))
            if v.is_finite() && (-2147483648.0..2147483648.0).contains(&v) =>
        {
            Ok(Value::I32(v as i32))
        }
        (Type::U8, Value::F32(v)) if v.is_finite() && (0.0..256.0).contains(&v) => {
            Ok(Value::U8(v as u8))
        }
        (Type::U16, Value::F32(v)) if v.is_finite() && (0.0..65536.0).contains(&v) => {
            Ok(Value::U16(v as u16))
        }
        (Type::U32, Value::F32(v)) if v.is_finite() && (0.0..4294967296.0).contains(&v) => {
            Ok(Value::U32(v as u32))
        }
        (Type::U64, Value::F32(v))
            if v.is_finite() && (0.0..18446744073709551616.0).contains(&v) =>
        {
            Ok(Value::U64(v as u64))
        }
        (Type::I8, Value::F16(v))
            if f32_from_f16(v).is_finite() && (-128.0..128.0).contains(&f32_from_f16(v)) =>
        {
            Ok(Value::I8(f32_from_f16(v) as i8))
        }
        (Type::I16, Value::F16(v))
            if f32_from_f16(v).is_finite() && (-32768.0..32768.0).contains(&f32_from_f16(v)) =>
        {
            Ok(Value::I16(f32_from_f16(v) as i16))
        }
        (Type::I32, Value::F16(v))
            if f32_from_f16(v).is_finite()
                && (-2147483648.0..2147483648.0).contains(&f32_from_f16(v)) =>
        {
            Ok(Value::I32(f32_from_f16(v) as i32))
        }
        (Type::U8, Value::F16(v))
            if f32_from_f16(v).is_finite() && (0.0..256.0).contains(&f32_from_f16(v)) =>
        {
            Ok(Value::U8(f32_from_f16(v) as u8))
        }
        (Type::U16, Value::F16(v))
            if f32_from_f16(v).is_finite() && (0.0..65536.0).contains(&f32_from_f16(v)) =>
        {
            Ok(Value::U16(f32_from_f16(v) as u16))
        }
        (Type::U32, Value::F16(v))
            if f32_from_f16(v).is_finite() && (0.0..4294967296.0).contains(&f32_from_f16(v)) =>
        {
            Ok(Value::U32(f32_from_f16(v) as u32))
        }
        (Type::U64, Value::F16(v))
            if f32_from_f16(v).is_finite()
                && (0.0..18446744073709551616.0).contains(&f32_from_f16(v)) =>
        {
            Ok(Value::U64(f32_from_f16(v) as u64))
        }
        (Type::I8, Value::BF16(v))
            if f32_from_bf16(v).is_finite() && (-128.0..128.0).contains(&f32_from_bf16(v)) =>
        {
            Ok(Value::I8(f32_from_bf16(v) as i8))
        }
        (Type::I16, Value::BF16(v))
            if f32_from_bf16(v).is_finite() && (-32768.0..32768.0).contains(&f32_from_bf16(v)) =>
        {
            Ok(Value::I16(f32_from_bf16(v) as i16))
        }
        (Type::I32, Value::BF16(v))
            if f32_from_bf16(v).is_finite()
                && (-2147483648.0..2147483648.0).contains(&f32_from_bf16(v)) =>
        {
            Ok(Value::I32(f32_from_bf16(v) as i32))
        }
        (Type::U8, Value::BF16(v))
            if f32_from_bf16(v).is_finite() && (0.0..256.0).contains(&f32_from_bf16(v)) =>
        {
            Ok(Value::U8(f32_from_bf16(v) as u8))
        }
        (Type::U16, Value::BF16(v))
            if f32_from_bf16(v).is_finite() && (0.0..65536.0).contains(&f32_from_bf16(v)) =>
        {
            Ok(Value::U16(f32_from_bf16(v) as u16))
        }
        (Type::U32, Value::BF16(v))
            if f32_from_bf16(v).is_finite() && (0.0..4294967296.0).contains(&f32_from_bf16(v)) =>
        {
            Ok(Value::U32(f32_from_bf16(v) as u32))
        }
        (Type::U64, Value::BF16(v))
            if f32_from_bf16(v).is_finite()
                && (0.0..18446744073709551616.0).contains(&f32_from_bf16(v)) =>
        {
            Ok(Value::U64(f32_from_bf16(v) as u64))
        }
        (Type::U64, Value::U32(v)) => Ok(Value::U64(v as u64)),
        (Type::U64, Value::U16(v)) => Ok(Value::U64(v as u64)),
        (Type::U64, Value::U8(v)) => Ok(Value::U64(v as u64)),
        (Type::F64, Value::U8(v)) => Ok(Value::Float(v as f64)),
        (Type::F64, Value::U16(v)) => Ok(Value::Float(v as f64)),
        (Type::F64, Value::U32(v)) => Ok(Value::Float(v as f64)),
        (Type::F64, Value::U64(v)) => Ok(Value::Float(v as f64)),
        (Type::F64, Value::I8(v)) => Ok(Value::Float(v as f64)),
        (Type::F64, Value::I16(v)) => Ok(Value::Float(v as f64)),
        (Type::F64, Value::I32(v)) => Ok(Value::Float(v as f64)),
        (Type::F32, Value::U8(v)) => Ok(Value::F32(v as f32)),
        (Type::F32, Value::U16(v)) => Ok(Value::F32(v as f32)),
        (Type::F32, Value::U32(v)) => Ok(Value::F32(v as f32)),
        (Type::F32, Value::U64(v)) => Ok(Value::F32(v as f32)),
        (Type::F32, Value::I8(v)) => Ok(Value::F32(v as f32)),
        (Type::F32, Value::I16(v)) => Ok(Value::F32(v as f32)),
        (Type::F32, Value::I32(v)) => Ok(Value::F32(v as f32)),
        (Type::F16, Value::Int(v)) => Ok(Value::F16(f16_from_f32(v as f32))),
        (Type::F16, Value::U8(v)) => Ok(Value::F16(f16_from_f32(v as f32))),
        (Type::F16, Value::U16(v)) => Ok(Value::F16(f16_from_f32(v as f32))),
        (Type::F16, Value::U32(v)) => Ok(Value::F16(f16_from_f32(v as f32))),
        (Type::F16, Value::U64(v)) => Ok(Value::F16(f16_from_f32(v as f32))),
        (Type::F16, Value::I8(v)) => Ok(Value::F16(f16_from_f32(v as f32))),
        (Type::F16, Value::I16(v)) => Ok(Value::F16(f16_from_f32(v as f32))),
        (Type::F16, Value::I32(v)) => Ok(Value::F16(f16_from_f32(v as f32))),
        (Type::F16, Value::BF16(v)) => Ok(Value::F16(f16_from_f32(f32_from_bf16(v)))),
        (Type::BF16, Value::Int(v)) => Ok(Value::BF16(bf16_from_f32(v as f32))),
        (Type::BF16, Value::U8(v)) => Ok(Value::BF16(bf16_from_f32(v as f32))),
        (Type::BF16, Value::U16(v)) => Ok(Value::BF16(bf16_from_f32(v as f32))),
        (Type::BF16, Value::U32(v)) => Ok(Value::BF16(bf16_from_f32(v as f32))),
        (Type::BF16, Value::U64(v)) => Ok(Value::BF16(bf16_from_f32(v as f32))),
        (Type::BF16, Value::I8(v)) => Ok(Value::BF16(bf16_from_f32(v as f32))),
        (Type::BF16, Value::I16(v)) => Ok(Value::BF16(bf16_from_f32(v as f32))),
        (Type::BF16, Value::I32(v)) => Ok(Value::BF16(bf16_from_f32(v as f32))),
        (Type::BF16, Value::F16(v)) => Ok(Value::BF16(bf16_from_f32(f32_from_f16(v)))),
        (Type::I64, Value::I8(v)) => Ok(Value::Int(v as i64)),
        (Type::I64, Value::I16(v)) => Ok(Value::Int(v as i64)),
        (Type::I64, Value::I32(v)) => Ok(Value::Int(v as i64)),
        (Type::I64, Value::F32(v))
            if v.is_finite() && (-9223372036854775808.0..9223372036854775808.0).contains(&v) =>
        {
            Ok(Value::Int(v as i64))
        }
        (Type::I64, Value::F16(v)) if f32_from_f16(v).is_finite() => {
            Ok(Value::Int(f32_from_f16(v) as i64))
        }
        (Type::I64, Value::BF16(v)) if f32_from_bf16(v).is_finite() => {
            Ok(Value::Int(f32_from_bf16(v) as i64))
        }
        (Type::I8, Value::I16(v)) if (-128..=127).contains(&v) => Ok(Value::I8(v as i8)),
        (Type::I8, Value::I32(v)) if (-128..=127).contains(&v) => Ok(Value::I8(v as i8)),
        (Type::I16, Value::I8(v)) => Ok(Value::I16(v as i16)),
        (Type::I16, Value::I32(v)) if (-32768..=32767).contains(&v) => Ok(Value::I16(v as i16)),
        (Type::I32, Value::I8(v)) => Ok(Value::I32(v as i32)),
        (Type::I32, Value::I16(v)) => Ok(Value::I32(v as i32)),
        (Type::U8, Value::I8(v)) if v >= 0 => Ok(Value::U8(v as u8)),
        (Type::U8, Value::I16(v)) if (0..=255).contains(&v) => Ok(Value::U8(v as u8)),
        (Type::U8, Value::I32(v)) if (0..=255).contains(&v) => Ok(Value::U8(v as u8)),
        (Type::U16, Value::I8(v)) if v >= 0 => Ok(Value::U16(v as u16)),
        (Type::U16, Value::I16(v)) if v >= 0 => Ok(Value::U16(v as u16)),
        (Type::U16, Value::I32(v)) if (0..=65535).contains(&v) => Ok(Value::U16(v as u16)),
        (Type::U32, Value::I8(v)) if v >= 0 => Ok(Value::U32(v as u32)),
        (Type::U32, Value::I16(v)) if v >= 0 => Ok(Value::U32(v as u32)),
        (Type::U32, Value::I32(v)) if v >= 0 => Ok(Value::U32(v as u32)),
        (Type::U64, Value::I8(v)) if v >= 0 => Ok(Value::U64(v as u64)),
        (Type::U64, Value::I16(v)) if v >= 0 => Ok(Value::U64(v as u64)),
        (Type::U64, Value::I32(v)) if v >= 0 => Ok(Value::U64(v as u64)),
        (Type::U16, Value::U8(v)) => Ok(Value::U16(v as u16)),
        (Type::U32, Value::U8(v)) => Ok(Value::U32(v as u32)),
        (Type::U32, Value::U16(v)) => Ok(Value::U32(v as u32)),
        _ => Err(error(
            span,
            "E_CAST",
            "numeric operand required for conversion or value out of range",
        )),
    }
}
pub(crate) fn bf16_from_f32(v: f32) -> u16 {
    // Round-to-nearest-even: add 0x7FFF + lsb before truncating to top 16 bits
    let bits = v.to_bits().wrapping_add(0x7FFF + ((v.to_bits() >> 16) & 1));
    (bits >> 16) as u16
}
pub(crate) fn f32_from_bf16(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}
pub(crate) fn f16_from_f32(v: f32) -> u16 {
    // IEEE 754 half conversion with round-to-nearest-even
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut exp = ((bits >> 23) & 0xff) as i32;
    let mut frac = bits & 0x7fffff;
    if exp == 0xff {
        // Inf or NaN
        return sign | 0x7c00 | if frac != 0 { 0x200 } else { 0 };
    }
    exp -= 112; // 127 - 15
    if exp >= 31 {
        return sign | 0x7c00; // Inf
    }
    if exp <= 0 {
        if exp < -10 {
            return sign; // Underflow to zero
        }
        frac |= 0x800000;
        let shift = (14 - exp) as u32;
        let half_frac = frac >> shift;
        let rem = frac & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let rounded = half_frac
            + if rem > halfway || (rem == halfway && (half_frac & 1) == 1) {
                1
            } else {
                0
            };
        return sign | (rounded as u16);
    }
    // Normal: round fraction from 23 to 10 bits
    let half_frac = frac >> 13;
    let rem = frac & 0x1fff;
    let rounded = half_frac
        + if rem > 0x1000 || (rem == 0x1000 && (half_frac & 1) == 1) {
            1
        } else {
            0
        };
    if rounded == 0x400 {
        // Overflowed mantissa
        if exp == 30 {
            return sign | 0x7c00;
        }
        return sign | (((exp + 1) as u16) << 10);
    }
    sign | (((exp as u16) << 10) | (rounded as u16))
}
pub(crate) fn f32_from_f16(v: u16) -> f32 {
    let sign = ((v >> 15) & 1) as u32;
    let exp = ((v >> 10) & 0x1f) as i32;
    let frac = (v & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // Subnormal half -> normalize
            let mut e = -14i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}
pub(super) fn negate<'a>(value: Value<'a>, span: &Span) -> Result<Value<'a>, Error> {
    match value {
        Value::Int(v) => v
            .checked_neg()
            .map(Value::Int)
            .ok_or_else(|| error(span, "E_OVERFLOW", "integer negation overflow")),
        Value::I8(v) => v
            .checked_neg()
            .map(Value::I8)
            .ok_or_else(|| error(span, "E_OVERFLOW", "integer negation overflow")),
        Value::I16(v) => v
            .checked_neg()
            .map(Value::I16)
            .ok_or_else(|| error(span, "E_OVERFLOW", "integer negation overflow")),
        Value::I32(v) => v
            .checked_neg()
            .map(Value::I32)
            .ok_or_else(|| error(span, "E_OVERFLOW", "integer negation overflow")),
        Value::I4(v) => {
            if v == -8 {
                Err(error(span, "E_OVERFLOW", "i4 negation overflow"))
            } else {
                Ok(Value::I4(-v))
            }
        }
        Value::Trit(v) => Ok(Value::Trit(-v)),
        Value::F8E4M3(v) => Ok(Value::F8E4M3(v ^ 0x80)),
        Value::Float(v) => Ok(Value::Float(-v)),
        Value::F32(v) => Ok(Value::F32(-v)),
        Value::F16(v) => Ok(Value::F16(v ^ 0x8000)),
        Value::BF16(v) => Ok(Value::BF16(v ^ 0x8000)),
        Value::U8(_) | Value::U16(_) | Value::U32(_) | Value::U64(_) => {
            Err(error(span, "E_TYPE", "unsigned negation not allowed"))
        }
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
    if op == '&' || op == '|' {
        return match (a, b) {
            (Value::Bool(x), Value::Bool(y)) => {
                Ok(Value::Bool(if op == '&' { x && y } else { x || y }))
            }
            _ => Err(error(span, "E_TYPE", "invalid boolean operands")),
        };
    }
    if op == '=' {
        return match (a, b) {
            (Value::Int(x), Value::Int(y)) => Ok(Value::Bool(x == y)),
            (Value::Float(x), Value::Float(y)) => Ok(Value::Bool(x == y)),
            (Value::U8(x), Value::U8(y)) => Ok(Value::Bool(x == y)),
            (Value::U16(x), Value::U16(y)) => Ok(Value::Bool(x == y)),
            (Value::U32(x), Value::U32(y)) => Ok(Value::Bool(x == y)),
            (Value::U64(x), Value::U64(y)) => Ok(Value::Bool(x == y)),
            (Value::I8(x), Value::I8(y)) => Ok(Value::Bool(x == y)),
            (Value::I16(x), Value::I16(y)) => Ok(Value::Bool(x == y)),
            (Value::I32(x), Value::I32(y)) => Ok(Value::Bool(x == y)),
            (Value::F16(x), Value::F16(y)) => Ok(Value::Bool(f32_from_f16(x) == f32_from_f16(y))),
            (Value::F32(x), Value::F32(y)) => Ok(Value::Bool(x == y)),
            (Value::BF16(x), Value::BF16(y)) => {
                Ok(Value::Bool(f32_from_bf16(x) == f32_from_bf16(y)))
            }
            (Value::F8E4M3(x), Value::F8E4M3(y)) => {
                Ok(Value::Bool(f64_from_f8_e4m3(x) == f64_from_f8_e4m3(y)))
            }
            (Value::I4(x), Value::I4(y)) => Ok(Value::Bool(x == y)),
            (Value::Trit(x), Value::Trit(y)) => Ok(Value::Bool(x == y)),
            (Value::Bool(x), Value::Bool(y)) => Ok(Value::Bool(x == y)),
            (Value::Str(x), Value::Str(y)) => Ok(Value::Bool(x == y)),
            _ => Err(error(span, "E_TYPE", "invalid equality operands")),
        };
    }
    if op == 'n' {
        return match (a, b) {
            (Value::Int(x), Value::Int(y)) => Ok(Value::Bool(x != y)),
            (Value::Float(x), Value::Float(y)) => Ok(Value::Bool(x != y)),
            (Value::U8(x), Value::U8(y)) => Ok(Value::Bool(x != y)),
            (Value::U16(x), Value::U16(y)) => Ok(Value::Bool(x != y)),
            (Value::U32(x), Value::U32(y)) => Ok(Value::Bool(x != y)),
            (Value::U64(x), Value::U64(y)) => Ok(Value::Bool(x != y)),
            (Value::I8(x), Value::I8(y)) => Ok(Value::Bool(x != y)),
            (Value::I16(x), Value::I16(y)) => Ok(Value::Bool(x != y)),
            (Value::I32(x), Value::I32(y)) => Ok(Value::Bool(x != y)),
            (Value::F16(x), Value::F16(y)) => Ok(Value::Bool(f32_from_f16(x) != f32_from_f16(y))),
            (Value::F32(x), Value::F32(y)) => Ok(Value::Bool(x != y)),
            (Value::BF16(x), Value::BF16(y)) => {
                Ok(Value::Bool(f32_from_bf16(x) != f32_from_bf16(y)))
            }
            (Value::F8E4M3(x), Value::F8E4M3(y)) => {
                Ok(Value::Bool(f64_from_f8_e4m3(x) != f64_from_f8_e4m3(y)))
            }
            (Value::I4(x), Value::I4(y)) => Ok(Value::Bool(x != y)),
            (Value::Trit(x), Value::Trit(y)) => Ok(Value::Bool(x != y)),
            (Value::Bool(x), Value::Bool(y)) => Ok(Value::Bool(x != y)),
            (Value::Str(x), Value::Str(y)) => Ok(Value::Bool(x != y)),
            _ => Err(error(span, "E_TYPE", "invalid inequality operands")),
        };
    }
    if matches!(op, '<' | 'l' | '>' | 'g') {
        macro_rules! ord {
            ($x:expr, $y:expr) => {
                Ok(Value::Bool(match op {
                    '<' => $x < $y,
                    'l' => $x <= $y,
                    '>' => $x > $y,
                    _ => $x >= $y,
                }))
            };
        }
        return match (a, b) {
            (Value::Int(x), Value::Int(y)) => ord!(x, y),
            (Value::Float(x), Value::Float(y)) => ord!(x, y),
            (Value::U8(x), Value::U8(y)) => ord!(x, y),
            (Value::U16(x), Value::U16(y)) => ord!(x, y),
            (Value::U32(x), Value::U32(y)) => ord!(x, y),
            (Value::U64(x), Value::U64(y)) => ord!(x, y),
            (Value::I8(x), Value::I8(y)) => ord!(x, y),
            (Value::I16(x), Value::I16(y)) => ord!(x, y),
            (Value::I32(x), Value::I32(y)) => ord!(x, y),
            (Value::F16(x), Value::F16(y)) => ord!(f32_from_f16(x), f32_from_f16(y)),
            (Value::F32(x), Value::F32(y)) => ord!(x, y),
            (Value::BF16(x), Value::BF16(y)) => ord!(f32_from_bf16(x), f32_from_bf16(y)),
            (Value::F8E4M3(x), Value::F8E4M3(y)) => ord!(f64_from_f8_e4m3(x), f64_from_f8_e4m3(y)),
            (Value::I4(x), Value::I4(y)) => ord!(x, y),
            (Value::Trit(x), Value::Trit(y)) => ord!(x, y),
            _ => Err(error(span, "E_TYPE", "invalid ordering operands")),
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
        (Value::I8(x), Value::I8(y)) => {
            narrow_signed(op, x as i64, y as i64, -128, 127, span).map(|v| Value::I8(v as i8))
        }
        (Value::I16(x), Value::I16(y)) => {
            narrow_signed(op, x as i64, y as i64, -32768, 32767, span).map(|v| Value::I16(v as i16))
        }
        (Value::I32(x), Value::I32(y)) => narrow_signed(
            op,
            x as i64,
            y as i64,
            i32::MIN as i64,
            i32::MAX as i64,
            span,
        )
        .map(|v| Value::I32(v as i32)),
        (Value::I4(x), Value::I4(y)) => {
            narrow_signed(op, x as i64, y as i64, -8, 7, span).map(|v| Value::I4(v as i8))
        }
        (Value::Trit(x), Value::Trit(y)) => {
            narrow_signed(op, x as i64, y as i64, -1, 1, span).map(|v| Value::Trit(v as i8))
        }
        (Value::F8E4M3(x), Value::F8E4M3(y)) => Ok(Value::F8E4M3(f8_e4m3_from_f64(float_op(
            op,
            f64_from_f8_e4m3(x),
            f64_from_f8_e4m3(y),
        )))),
        (Value::Simd(x), Value::Simd(y)) => {
            if x.len() != y.len() {
                return Err(error(span, "E_SHAPE", "SIMD lane mismatch"));
            }
            fuel.tick(x.len(), span)?;
            let out = x
                .into_iter()
                .zip(y)
                .map(|(l, r)| float_op(op, l, r))
                .collect();
            Ok(Value::Simd(out))
        }
        (Value::Float(x), Value::Float(y)) => Ok(Value::Float(float_op(op, x, y))),
        (Value::U8(x), Value::U8(y)) => {
            let v = match op {
                '+' => x.checked_add(y),
                '-' => x.checked_sub(y),
                '*' => x.checked_mul(y),
                '/' => {
                    if y == 0 {
                        return Err(error(span, "E_DIV_ZERO", "division by zero"));
                    } else {
                        x.checked_div(y)
                    }
                }
                _ => None,
            };
            v.map(Value::U8)
                .ok_or_else(|| error(span, "E_OVERFLOW", "integer arithmetic overflow"))
        }
        (Value::U16(x), Value::U16(y)) => {
            let v = match op {
                '+' => x.checked_add(y),
                '-' => x.checked_sub(y),
                '*' => x.checked_mul(y),
                '/' => {
                    if y == 0 {
                        return Err(error(span, "E_DIV_ZERO", "division by zero"));
                    } else {
                        x.checked_div(y)
                    }
                }
                _ => None,
            };
            v.map(Value::U16)
                .ok_or_else(|| error(span, "E_OVERFLOW", "integer arithmetic overflow"))
        }
        (Value::U32(x), Value::U32(y)) => {
            let v = match op {
                '+' => x.checked_add(y),
                '-' => x.checked_sub(y),
                '*' => x.checked_mul(y),
                '/' => {
                    if y == 0 {
                        return Err(error(span, "E_DIV_ZERO", "division by zero"));
                    } else {
                        x.checked_div(y)
                    }
                }
                _ => None,
            };
            v.map(Value::U32)
                .ok_or_else(|| error(span, "E_OVERFLOW", "integer arithmetic overflow"))
        }
        (Value::U64(x), Value::U64(y)) => {
            let v = match op {
                '+' => x.checked_add(y),
                '-' => x.checked_sub(y),
                '*' => x.checked_mul(y),
                '/' => {
                    if y == 0 {
                        return Err(error(span, "E_DIV_ZERO", "division by zero"));
                    } else {
                        x.checked_div(y)
                    }
                }
                _ => None,
            };
            v.map(Value::U64)
                .ok_or_else(|| error(span, "E_OVERFLOW", "integer arithmetic overflow"))
        }
        (Value::F32(x), Value::F32(y)) => Ok(Value::F32(match op {
            '+' => x + y,
            '-' => x - y,
            '*' => x * y,
            '/' => x / y,
            _ => f32::NAN,
        })),
        (Value::F16(x), Value::F16(y)) => Ok(Value::F16(f16_from_f32(match op {
            '+' => f32_from_f16(x) + f32_from_f16(y),
            '-' => f32_from_f16(x) - f32_from_f16(y),
            '*' => f32_from_f16(x) * f32_from_f16(y),
            '/' => f32_from_f16(x) / f32_from_f16(y),
            _ => f32::NAN,
        }))),
        (Value::BF16(x), Value::BF16(y)) => Ok(Value::BF16(bf16_from_f32(match op {
            '+' => f32_from_bf16(x) + f32_from_bf16(y),
            '-' => f32_from_bf16(x) - f32_from_bf16(y),
            '*' => f32_from_bf16(x) * f32_from_bf16(y),
            '/' => f32_from_bf16(x) / f32_from_bf16(y),
            _ => f32::NAN,
        }))),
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
        (
            Value::TensorBF16 {
                rows: m,
                cols: k,
                data: a,
            },
            Value::TensorBF16 {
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
                let mut data = allocate_bf16(size, span)?;
                if let Some(path) = worker {
                    // BF16 matmul uses opcode 13 (5 + 8)
                    super::device::compute(path, [13, m, k, n], &a, &b, &mut data, span)?;
                } else {
                    // Naive matmul: data[i * n + j] = sum_l a[i * k + l] * b[l * n + j]
                    for i in 0..m {
                        for j in 0..n {
                            let mut sum = 0.0f32;
                            for l in 0..k {
                                sum += f32_from_bf16(a[i * k + l]) * f32_from_bf16(b[l * n + j]);
                            }
                            data[i * n + j] = bf16_from_f32(sum);
                        }
                    }
                }
                Ok(Value::TensorBF16 {
                    rows: m,
                    cols: n,
                    data,
                })
            } else {
                if m != j || k != n {
                    return Err(error(span, "E_SHAPE", "elementwise shapes differ"));
                }
                fuel.tick(a.len(), span)?;
                let mut data = allocate_bf16(a.len(), span)?;
                if let Some(path) = worker {
                    let opcode = match op {
                        '+' => 9,
                        '-' => 10,
                        '*' => 11,
                        '/' => 12,
                        _ => return Err(error(span, "E_TYPE", "invalid tensor operation")),
                    };
                    super::device::compute(path, [opcode, m, k, k], &a, &b, &mut data, span)?;
                } else {
                    for ((out, x), y) in data.iter_mut().zip(&a).zip(&b) {
                        *out =
                            bf16_from_f32(float_op_f32(op, f32_from_bf16(*x), f32_from_bf16(*y)));
                    }
                }
                Ok(Value::TensorBF16 {
                    rows: m,
                    cols: k,
                    data,
                })
            }
        }
        (
            Value::TensorFP16 {
                rows: m,
                cols: k,
                data: a,
            },
            Value::TensorFP16 {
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
                let mut data = allocate_fp16(size, span)?;
                if let Some(path) = worker {
                    // FP16 matmul uses opcode 21 (5 + 16)
                    super::device::compute(path, [21, m, k, n], &a, &b, &mut data, span)?;
                } else {
                    for i in 0..m {
                        for j in 0..n {
                            let mut sum = 0.0f32;
                            for l in 0..k {
                                sum += f32_from_f16(a[i * k + l]) * f32_from_f16(b[l * n + j]);
                            }
                            data[i * n + j] = f16_from_f32(sum);
                        }
                    }
                }
                Ok(Value::TensorFP16 {
                    rows: m,
                    cols: n,
                    data,
                })
            } else {
                if m != j || k != n {
                    return Err(error(span, "E_SHAPE", "elementwise shapes differ"));
                }
                fuel.tick(a.len(), span)?;
                let mut data = allocate_fp16(a.len(), span)?;
                if let Some(path) = worker {
                    let opcode = match op {
                        '+' => 17,
                        '-' => 18,
                        '*' => 19,
                        '/' => 20,
                        _ => return Err(error(span, "E_TYPE", "invalid tensor operation")),
                    };
                    super::device::compute(path, [opcode, m, k, k], &a, &b, &mut data, span)?;
                } else {
                    for ((out, x), y) in data.iter_mut().zip(&a).zip(&b) {
                        *out = f16_from_f32(float_op_f32(op, f32_from_f16(*x), f32_from_f16(*y)));
                    }
                }
                Ok(Value::TensorFP16 {
                    rows: m,
                    cols: k,
                    data,
                })
            }
        }
        (Value::Dyn(a), Value::Dyn(b)) => {
            // Dynamic-rank tensors dispatch to the device for supported dtypes.
            // Mismatched dtypes are rejected explicitly.
            match (a.dtype(), b.dtype()) {
                (tensor::TensorDtype::F64, tensor::TensorDtype::F64) => {
                    let device_ad = |t: &tensor::TensorData| -> Result<Vec<f64>, Error> {
                        t.to_dense_f64(span)
                    };
                    if op == '@' {
                        if a.rank() != 2 || b.rank() != 2 {
                            return Err(error(span, "E_SHAPE", "@ requires two rank-2 tensors"));
                        }
                        let (m, k, j, n) = (a.shape()[0], a.shape()[1], b.shape()[0], b.shape()[1]);
                        if k != j {
                            return Err(error(
                                span,
                                "E_SHAPE",
                                format!("[{m}, {k}] @ [{j}, {n}]: inner dimensions {k} and {j} are incompatible"),
                            ));
                        }
                        let size = tensor::area(m, n, span)?;
                        let cost = size
                            .checked_mul(k)
                            .ok_or_else(|| error(span, "E_LIMIT", "matrix work overflow"))?;
                        fuel.tick(cost, span)?;
                        let ad = a.to_dense_f64(span)?;
                        let bd = b.to_dense_f64(span)?;
                        let mut data = allocate(size, span)?;
                        if let Some(path) = worker {
                            super::device::compute(path, [5, m, k, n], &ad, &bd, &mut data, span)?;
                        } else {
                            for (left_row, output) in
                                ad.chunks_exact(k).zip(data.chunks_exact_mut(n))
                            {
                                for (&left, right_row) in left_row.iter().zip(bd.chunks_exact(n)) {
                                    for (cell, &right) in output.iter_mut().zip(right_row) {
                                        *cell += left * right;
                                    }
                                }
                            }
                        }
                        Ok(Value::Dyn(tensor::TensorData::fresh_f64(
                            vec![m, n],
                            data,
                            span,
                        )?))
                    } else {
                        if a.shape() != b.shape() {
                            return Err(error(span, "E_SHAPE", "elementwise shapes differ"));
                        }
                        let n = a.elements();
                        fuel.tick(n, span)?;
                        let ad = device_ad(&a)?;
                        let bd = device_ad(&b)?;
                        let mut data = allocate(n, span)?;
                        if let Some(path) = worker {
                            let opcode = match op {
                                '+' => 1,
                                '-' => 2,
                                '*' => 3,
                                '/' => 4,
                                _ => return Err(error(span, "E_TYPE", "invalid tensor operation")),
                            };
                            // Rank-2 elementwise uses classic header; dynamic-rank uses new header
                            let header = if a.rank() == 2 {
                                [opcode, a.shape()[0], a.shape()[1], a.shape()[1]]
                            } else {
                                let shape = a.shape();
                                let mut h = [opcode, a.rank(), 0, 0];
                                for (i, &d) in shape.iter().enumerate().take(4) {
                                    h[i + 2] = d;
                                }
                                h
                            };
                            super::device::compute(path, header, &ad, &bd, &mut data, span)?;
                        } else {
                            for ((out, x), y) in data.iter_mut().zip(&ad).zip(&bd) {
                                *out = float_op(op, *x, *y);
                            }
                        }
                        Ok(Value::Dyn(tensor::TensorData::fresh_f64(
                            a.shape().to_vec(),
                            data,
                            span,
                        )?))
                    }
                }
                (tensor::TensorDtype::BF16, tensor::TensorDtype::BF16) => {
                    if op == '@' {
                        if a.rank() != 2 || b.rank() != 2 {
                            return Err(error(span, "E_SHAPE", "@ requires two rank-2 tensors"));
                        }
                        let (m, k, j, n) = (a.shape()[0], a.shape()[1], b.shape()[0], b.shape()[1]);
                        if k != j {
                            return Err(error(
                                span,
                                "E_SHAPE",
                                format!("[{m}, {k}] @ [{j}, {n}]: inner dimensions {k} and {j} are incompatible"),
                            ));
                        }
                        let size = tensor::area(m, n, span)?;
                        let cost = size
                            .checked_mul(k)
                            .ok_or_else(|| error(span, "E_LIMIT", "matrix work overflow"))?;
                        fuel.tick(cost, span)?;
                        let ad = a.to_dense_bf16(span)?;
                        let bd = b.to_dense_bf16(span)?;
                        let mut data = allocate_bf16(size, span)?;
                        if let Some(path) = worker {
                            // BF16 matmul uses opcode 13 (5 + 8)
                            super::device::compute(path, [13, m, k, n], &ad, &bd, &mut data, span)?;
                        } else {
                            for i in 0..m {
                                for j in 0..n {
                                    let mut sum = 0.0f32;
                                    for l in 0..k {
                                        sum += f32_from_bf16(ad[i * k + l])
                                            * f32_from_bf16(bd[l * n + j]);
                                    }
                                    data[i * n + j] = bf16_from_f32(sum);
                                }
                            }
                        }
                        Ok(Value::Dyn(tensor::TensorData::fresh_bf16(
                            vec![m, n],
                            data,
                            span,
                        )?))
                    } else {
                        if a.shape() != b.shape() {
                            return Err(error(span, "E_SHAPE", "elementwise shapes differ"));
                        }
                        let n = a.elements();
                        fuel.tick(n, span)?;
                        let ad = a.to_dense_bf16(span)?;
                        let bd = b.to_dense_bf16(span)?;
                        let mut data = allocate_bf16(n, span)?;
                        if let Some(path) = worker {
                            let opcode = match op {
                                '+' => 9,
                                '-' => 10,
                                '*' => 11,
                                '/' => 12,
                                _ => return Err(error(span, "E_TYPE", "invalid tensor operation")),
                            };
                            // BF16 elementwise: rank-2 uses classic header, dynamic-rank uses new header
                            let header = if a.rank() == 2 {
                                [opcode, a.shape()[0], a.shape()[1], a.shape()[1]]
                            } else {
                                let shape = a.shape();
                                let mut h = [opcode, a.rank(), 0, 0];
                                for (i, &d) in shape.iter().enumerate().take(4) {
                                    h[i + 2] = d;
                                }
                                h
                            };
                            super::device::compute(path, header, &ad, &bd, &mut data, span)?;
                        } else {
                            for ((out, x), y) in data.iter_mut().zip(&ad).zip(&bd) {
                                *out = bf16_from_f32(float_op_f32(
                                    op,
                                    f32_from_bf16(*x),
                                    f32_from_bf16(*y),
                                ));
                            }
                        }
                        Ok(Value::Dyn(tensor::TensorData::fresh_bf16(
                            a.shape().to_vec(),
                            data,
                            span,
                        )?))
                    }
                }
                (tensor::TensorDtype::FP16, tensor::TensorDtype::FP16) => {
                    if op == '@' {
                        if a.rank() != 2 || b.rank() != 2 {
                            return Err(error(span, "E_SHAPE", "@ requires two rank-2 tensors"));
                        }
                        let (m, k, j, n) = (a.shape()[0], a.shape()[1], b.shape()[0], b.shape()[1]);
                        if k != j {
                            return Err(error(
                                span,
                                "E_SHAPE",
                                format!("[{m}, {k}] @ [{j}, {n}]: inner dimensions {k} and {j} are incompatible"),
                            ));
                        }
                        let size = tensor::area(m, n, span)?;
                        let cost = size
                            .checked_mul(k)
                            .ok_or_else(|| error(span, "E_LIMIT", "matrix work overflow"))?;
                        fuel.tick(cost, span)?;
                        let ad = a.to_dense_fp16(span)?;
                        let bd = b.to_dense_fp16(span)?;
                        let mut data = allocate_fp16(size, span)?;
                        if let Some(path) = worker {
                            // FP16 matmul uses opcode 21 (5 + 16)
                            super::device::compute(path, [21, m, k, n], &ad, &bd, &mut data, span)?;
                        } else {
                            for i in 0..m {
                                for j in 0..n {
                                    let mut sum = 0.0f32;
                                    for l in 0..k {
                                        sum += f32_from_f16(ad[i * k + l])
                                            * f32_from_f16(bd[l * n + j]);
                                    }
                                    data[i * n + j] = f16_from_f32(sum);
                                }
                            }
                        }
                        Ok(Value::Dyn(tensor::TensorData::fresh_fp16(
                            vec![m, n],
                            data,
                            span,
                        )?))
                    } else {
                        if a.shape() != b.shape() {
                            return Err(error(span, "E_SHAPE", "elementwise shapes differ"));
                        }
                        let n = a.elements();
                        fuel.tick(n, span)?;
                        let ad = a.to_dense_fp16(span)?;
                        let bd = b.to_dense_fp16(span)?;
                        let mut data = allocate_fp16(n, span)?;
                        if let Some(path) = worker {
                            let opcode = match op {
                                '+' => 17,
                                '-' => 18,
                                '*' => 19,
                                '/' => 20,
                                _ => return Err(error(span, "E_TYPE", "invalid tensor operation")),
                            };
                            // FP16 elementwise: rank-2 uses classic header, dynamic-rank uses new header
                            let header = if a.rank() == 2 {
                                [opcode, a.shape()[0], a.shape()[1], a.shape()[1]]
                            } else {
                                let shape = a.shape();
                                let mut h = [opcode, a.rank(), 0, 0];
                                for (i, &d) in shape.iter().enumerate().take(4) {
                                    h[i + 2] = d;
                                }
                                h
                            };
                            super::device::compute(path, header, &ad, &bd, &mut data, span)?;
                        } else {
                            for ((out, x), y) in data.iter_mut().zip(&ad).zip(&bd) {
                                *out = f16_from_f32(float_op_f32(
                                    op,
                                    f32_from_f16(*x),
                                    f32_from_f16(*y),
                                ));
                            }
                        }
                        Ok(Value::Dyn(tensor::TensorData::fresh_fp16(
                            a.shape().to_vec(),
                            data,
                            span,
                        )?))
                    }
                }
                _ => Err(error(
                    span,
                    "E_TYPE",
                    "mixed-dtype tensor arithmetic is not supported",
                )),
            }
        }
        _ => Err(error(span, "E_TYPE", "invalid arithmetic operands")),
    }
}
fn narrow_signed(op: char, x: i64, y: i64, min: i64, max: i64, span: &Span) -> Result<i64, Error> {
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
    let value = value.ok_or_else(|| error(span, "E_OVERFLOW", "integer arithmetic overflow"))?;
    if value < min || value > max {
        return Err(error(span, "E_OVERFLOW", "integer arithmetic overflow"));
    }
    Ok(value)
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
fn float_op_f32(op: char, x: f32, y: f32) -> f32 {
    match op {
        '+' => x + y,
        '-' => x - y,
        '*' => x * y,
        '/' => x / y,
        _ => f32::NAN,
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
