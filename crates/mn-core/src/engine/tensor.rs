use super::{error, Error, Span, MAX_ELEMENTS};

/// Rank limit for nested tensors (N02). Bounded for allocation safety.
pub(super) const MAX_RANK: usize = 4;

fn elements_of(shape: &[usize], span: &Span) -> Result<usize, Error> {
    if shape.is_empty() || shape.len() > MAX_RANK {
        return Err(error(span, "E_SHAPE", "tensor rank must be within 1..=4"));
    }
    let mut n: usize = 1;
    for &d in shape {
        if d == 0 {
            return Err(error(span, "E_SHAPE", "tensor dimensions must be positive"));
        }
        n = n
            .checked_mul(d)
            .filter(|v| *v <= MAX_ELEMENTS)
            .ok_or_else(|| {
                error(
                    span,
                    "E_LIMIT",
                    "tensor allocation exceeds element limit or overflows",
                )
            })?;
    }
    Ok(n)
}

fn strides_of(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![0usize; shape.len()];
    let mut acc = 1usize;
    for i in (0..shape.len()).rev() {
        strides[i] = acc;
        acc *= shape[i];
    }
    strides
}

/// Element dtype tag for device tensor data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TensorDtype {
    F64,
    BF16,
    FP16,
}

impl TensorDtype {
    #[allow(dead_code)]
    pub(super) fn elem_size(self) -> usize {
        match self {
            TensorDtype::F64 => 8,
            TensorDtype::BF16 => 2,
            TensorDtype::FP16 => 2,
        }
    }
}

/// A runtime tensor: shared immutable buffer plus shape/strides/offset view.
///
/// Views are read-only slices of a base buffer created by [`TensorData::view`];
/// they never mutate the base (source values are immutable per SPEC). Writes
/// (`set`) clone-on-write through `Rc::make_mut`, so aliasing a base buffer
/// can never silently mutate another binding that shares it.
#[derive(Clone, Debug)]
pub(super) enum TensorData {
    F64 {
        shape: Vec<usize>,
        strides: Vec<usize>,
        offset: usize,
        buffer: std::rc::Rc<Vec<f64>>,
    },
    BF16 {
        shape: Vec<usize>,
        strides: Vec<usize>,
        offset: usize,
        buffer: std::rc::Rc<Vec<u16>>,
    },
    FP16 {
        shape: Vec<usize>,
        strides: Vec<usize>,
        offset: usize,
        buffer: std::rc::Rc<Vec<u16>>,
    },
}

impl TensorData {
    pub(super) fn dtype(&self) -> TensorDtype {
        match self {
            TensorData::F64 { .. } => TensorDtype::F64,
            TensorData::BF16 { .. } => TensorDtype::BF16,
            TensorData::FP16 { .. } => TensorDtype::FP16,
        }
    }

    pub(super) fn fresh_f64(shape: Vec<usize>, data: Vec<f64>, span: &Span) -> Result<Self, Error> {
        let n = elements_of(&shape, span)?;
        if data.len() != n {
            return Err(error(
                span,
                "E_SHAPE",
                "tensor data length does not match shape",
            ));
        }
        let strides = strides_of(&shape);
        Ok(Self::F64 {
            shape,
            strides,
            offset: 0,
            buffer: std::rc::Rc::new(data),
        })
    }

    pub(super) fn fresh_bf16(
        shape: Vec<usize>,
        data: Vec<u16>,
        span: &Span,
    ) -> Result<Self, Error> {
        let n = elements_of(&shape, span)?;
        if data.len() != n {
            return Err(error(
                span,
                "E_SHAPE",
                "tensor data length does not match shape",
            ));
        }
        let strides = strides_of(&shape);
        Ok(Self::BF16 {
            shape,
            strides,
            offset: 0,
            buffer: std::rc::Rc::new(data),
        })
    }

    pub(super) fn fresh_fp16(
        shape: Vec<usize>,
        data: Vec<u16>,
        span: &Span,
    ) -> Result<Self, Error> {
        let n = elements_of(&shape, span)?;
        if data.len() != n {
            return Err(error(
                span,
                "E_SHAPE",
                "tensor data length does not match shape",
            ));
        }
        let strides = strides_of(&shape);
        Ok(Self::FP16 {
            shape,
            strides,
            offset: 0,
            buffer: std::rc::Rc::new(data),
        })
    }

    pub(super) fn rank(&self) -> usize {
        match self {
            TensorData::F64 { shape, .. } => shape.len(),
            TensorData::BF16 { shape, .. } => shape.len(),
            TensorData::FP16 { shape, .. } => shape.len(),
        }
    }

    pub(super) fn shape(&self) -> &[usize] {
        match self {
            TensorData::F64 { shape, .. } => shape,
            TensorData::BF16 { shape, .. } => shape,
            TensorData::FP16 { shape, .. } => shape,
        }
    }

    pub(super) fn strides(&self) -> &[usize] {
        match self {
            TensorData::F64 { strides, .. } => strides,
            TensorData::BF16 { strides, .. } => strides,
            TensorData::FP16 { strides, .. } => strides,
        }
    }

    pub(super) fn offset(&self) -> usize {
        match self {
            TensorData::F64 { offset, .. } => *offset,
            TensorData::BF16 { offset, .. } => *offset,
            TensorData::FP16 { offset, .. } => *offset,
        }
    }

    pub(super) fn elements(&self) -> usize {
        self.shape().iter().product()
    }

    /// Flat logical index -> buffer index.
    fn buffer_index(&self, flat: usize) -> usize {
        let mut rem = flat;
        let mut idx = self.offset();
        for a in (0..self.shape().len()).rev() {
            let coord = rem % self.shape()[a];
            rem /= self.shape()[a];
            idx += coord * self.strides()[a];
        }
        idx
    }

    pub(super) fn get_f64(&self, flat: usize, span: &Span) -> Result<f64, Error> {
        if flat >= self.elements() {
            return Err(error(span, "E_SHAPE", "tensor index out of bounds"));
        }
        match self {
            TensorData::F64 { buffer, .. } => Ok(buffer[self.buffer_index(flat)]),
            _ => Err(error(span, "E_TYPE", "tensor is not f64")),
        }
    }

    pub(super) fn get_bf16(&self, flat: usize, span: &Span) -> Result<u16, Error> {
        if flat >= self.elements() {
            return Err(error(span, "E_SHAPE", "tensor index out of bounds"));
        }
        match self {
            TensorData::BF16 { buffer, .. } => Ok(buffer[self.buffer_index(flat)]),
            _ => Err(error(span, "E_TYPE", "tensor is not bf16")),
        }
    }

    pub(super) fn get_fp16(&self, flat: usize, span: &Span) -> Result<u16, Error> {
        if flat >= self.elements() {
            return Err(error(span, "E_SHAPE", "tensor index out of bounds"));
        }
        match self {
            TensorData::FP16 { buffer, .. } => Ok(buffer[self.buffer_index(flat)]),
            _ => Err(error(span, "E_TYPE", "tensor is not fp16")),
        }
    }

    /// Write with clone-on-write: if the buffer is shared, copy it first so
    /// other bindings/views still see the old values (immutability preserved).
    /// The copy goes through the checked allocator, never an infallible clone.
    pub(super) fn set_f64(&mut self, flat: usize, value: f64, span: &Span) -> Result<(), Error> {
        if flat >= self.elements() {
            return Err(error(span, "E_SHAPE", "tensor index out of bounds"));
        }
        let idx = self.buffer_index(flat);
        match self {
            TensorData::F64 { ref mut buffer, .. } => {
                if std::rc::Rc::get_mut(buffer).is_none() {
                    let mut copy = allocate(buffer.len(), span)?;
                    copy.copy_from_slice(buffer);
                    *buffer = std::rc::Rc::new(copy);
                }
                std::rc::Rc::get_mut(buffer).expect("unique after COW")[idx] = value;
            }
            _ => return Err(error(span, "E_TYPE", "tensor is not f64")),
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub(super) fn set_bf16(&mut self, flat: usize, value: u16, span: &Span) -> Result<(), Error> {
        if flat >= self.elements() {
            return Err(error(span, "E_SHAPE", "tensor index out of bounds"));
        }
        let idx = self.buffer_index(flat);
        match self {
            TensorData::BF16 { ref mut buffer, .. } => {
                if std::rc::Rc::get_mut(buffer).is_none() {
                    let mut copy = allocate_bf16(buffer.len(), span)?;
                    copy.copy_from_slice(buffer);
                    *buffer = std::rc::Rc::new(copy);
                }
                std::rc::Rc::get_mut(buffer).expect("unique after COW")[idx] = value;
            }
            _ => return Err(error(span, "E_TYPE", "tensor is not bf16")),
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub(super) fn set_fp16(&mut self, flat: usize, value: u16, span: &Span) -> Result<(), Error> {
        if flat >= self.elements() {
            return Err(error(span, "E_SHAPE", "tensor index out of bounds"));
        }
        let idx = self.buffer_index(flat);
        match self {
            TensorData::FP16 { ref mut buffer, .. } => {
                if std::rc::Rc::get_mut(buffer).is_none() {
                    let mut copy = allocate_fp16(buffer.len(), span)?;
                    copy.copy_from_slice(buffer);
                    *buffer = std::rc::Rc::new(copy);
                }
                std::rc::Rc::get_mut(buffer).expect("unique after COW")[idx] = value;
            }
            _ => return Err(error(span, "E_TYPE", "tensor is not fp16")),
        }
        Ok(())
    }

    /// Dense row-major copy of the logical elements, through the checked
    /// allocator so a failed reservation is `E_ALLOCATION`, not an abort.
    pub(super) fn to_dense_f64(&self, span: &Span) -> Result<Vec<f64>, Error> {
        let n = self.elements();
        let mut out = allocate(n, span)?;
        match self {
            TensorData::F64 {
                buffer,
                offset,
                strides: _,
                shape: _,
            } => {
                if self.is_contiguous() {
                    let start = *offset;
                    out.copy_from_slice(&buffer[start..start + n]);
                } else {
                    let s = self.shape();
                    let st = self.strides();
                    for (flat, cell) in out.iter_mut().enumerate() {
                        let mut rem = flat;
                        let mut idx = *offset;
                        for a in (0..s.len()).rev() {
                            let coord = rem % s[a];
                            rem /= s[a];
                            idx += coord * st[a];
                        }
                        *cell = buffer[idx];
                    }
                }
            }
            _ => return Err(error(span, "E_TYPE", "tensor is not f64")),
        }
        Ok(out)
    }

    pub(super) fn to_dense_bf16(&self, span: &Span) -> Result<Vec<u16>, Error> {
        let n = self.elements();
        let mut out = allocate_bf16(n, span)?;
        match self {
            TensorData::BF16 {
                buffer,
                offset,
                strides: _,
                shape: _,
            } => {
                if self.is_contiguous() {
                    let start = *offset;
                    out.copy_from_slice(&buffer[start..start + n]);
                } else {
                    let s = self.shape();
                    let st = self.strides();
                    for (flat, cell) in out.iter_mut().enumerate() {
                        let mut rem = flat;
                        let mut idx = *offset;
                        for a in (0..s.len()).rev() {
                            let coord = rem % s[a];
                            rem /= s[a];
                            idx += coord * st[a];
                        }
                        *cell = buffer[idx];
                    }
                }
            }
            _ => return Err(error(span, "E_TYPE", "tensor is not bf16")),
        }
        Ok(out)
    }

    pub(super) fn to_dense_fp16(&self, span: &Span) -> Result<Vec<u16>, Error> {
        let n = self.elements();
        let mut out = allocate_fp16(n, span)?;
        match self {
            TensorData::FP16 {
                buffer,
                offset,
                strides: _,
                shape: _,
            } => {
                if self.is_contiguous() {
                    let start = *offset;
                    out.copy_from_slice(&buffer[start..start + n]);
                } else {
                    let s = self.shape();
                    let st = self.strides();
                    for (flat, cell) in out.iter_mut().enumerate() {
                        let mut rem = flat;
                        let mut idx = *offset;
                        for a in (0..s.len()).rev() {
                            let coord = rem % s[a];
                            rem /= s[a];
                            idx += coord * st[a];
                        }
                        *cell = buffer[idx];
                    }
                }
            }
            _ => return Err(error(span, "E_TYPE", "tensor is not fp16")),
        }
        Ok(out)
    }

    pub(super) fn is_contiguous(&self) -> bool {
        match self {
            TensorData::F64 { strides, shape, .. } => *strides == strides_of(shape),
            TensorData::BF16 { strides, shape, .. } => *strides == strides_of(shape),
            TensorData::FP16 { strides, shape, .. } => *strides == strides_of(shape),
        }
    }

    /// Sub-view along axis 0: rows `start..start+count` of a rank>=1 tensor.
    /// The view shares the base buffer (read-only sharing). Bounds checked.
    pub(super) fn view_f64(&self, start: usize, count: usize, span: &Span) -> Result<Self, Error> {
        match self {
            TensorData::F64 {
                shape,
                strides,
                offset,
                buffer,
            } => {
                if shape.is_empty() {
                    return Err(error(span, "E_SHAPE", "cannot view a scalar tensor"));
                }
                let dim0 = shape[0];
                let end = start
                    .checked_add(count)
                    .ok_or_else(|| error(span, "E_LIMIT", "tensor view range overflow"))?;
                if count == 0 || end > dim0 {
                    return Err(error(span, "E_SHAPE", "tensor view range out of bounds"));
                }
                let mut new_shape = shape.clone();
                new_shape[0] = count;
                Ok(TensorData::F64 {
                    shape: new_shape,
                    strides: strides.clone(),
                    offset: *offset + start * strides[0],
                    buffer: buffer.clone(),
                })
            }
            _ => Err(error(span, "E_TYPE", "view only supports f64 tensors")),
        }
    }

    #[allow(dead_code)]
    pub(super) fn view_bf16(&self, start: usize, count: usize, span: &Span) -> Result<Self, Error> {
        match self {
            TensorData::BF16 {
                shape,
                strides,
                offset,
                buffer,
            } => {
                if shape.is_empty() {
                    return Err(error(span, "E_SHAPE", "cannot view a scalar tensor"));
                }
                let dim0 = shape[0];
                let end = start
                    .checked_add(count)
                    .ok_or_else(|| error(span, "E_LIMIT", "tensor view range overflow"))?;
                if count == 0 || end > dim0 {
                    return Err(error(span, "E_SHAPE", "tensor view range out of bounds"));
                }
                let mut new_shape = shape.clone();
                new_shape[0] = count;
                Ok(TensorData::BF16 {
                    shape: new_shape,
                    strides: strides.clone(),
                    offset: *offset + start * strides[0],
                    buffer: buffer.clone(),
                })
            }
            _ => Err(error(span, "E_TYPE", "view only supports bf16 tensors")),
        }
    }

    #[allow(dead_code)]
    pub(super) fn view_fp16(&self, start: usize, count: usize, span: &Span) -> Result<Self, Error> {
        match self {
            TensorData::FP16 {
                shape,
                strides,
                offset,
                buffer,
            } => {
                if shape.is_empty() {
                    return Err(error(span, "E_SHAPE", "cannot view a scalar tensor"));
                }
                let dim0 = shape[0];
                let end = start
                    .checked_add(count)
                    .ok_or_else(|| error(span, "E_LIMIT", "tensor view range overflow"))?;
                if count == 0 || end > dim0 {
                    return Err(error(span, "E_SHAPE", "tensor view range out of bounds"));
                }
                let mut new_shape = shape.clone();
                new_shape[0] = count;
                Ok(TensorData::FP16 {
                    shape: new_shape,
                    strides: strides.clone(),
                    offset: *offset + start * strides[0],
                    buffer: buffer.clone(),
                })
            }
            _ => Err(error(span, "E_TYPE", "view only supports fp16 tensors")),
        }
    }

    /// Transpose first two axes (rank-2 path used by std::tensor::transpose).
    pub(super) fn transpose2_f64(&self) -> Result<Self, Error> {
        match self {
            TensorData::F64 {
                shape,
                strides,
                offset,
                buffer,
            } => {
                if shape.len() < 2 {
                    return Err(error(
                        &span_none(),
                        "E_SHAPE",
                        "transpose2 requires rank-2 tensor",
                    ));
                }
                let mut new_shape = shape.clone();
                let mut new_strides = strides.clone();
                new_shape.swap(0, 1);
                new_strides.swap(0, 1);
                Ok(TensorData::F64 {
                    shape: new_shape,
                    strides: new_strides,
                    offset: *offset,
                    buffer: buffer.clone(),
                })
            }
            _ => Err(error(
                &span_none(),
                "E_TYPE",
                "transpose2 only supports f64 tensors",
            )),
        }
    }

    #[allow(dead_code)]
    pub(super) fn transpose2_bf16(&self) -> Result<Self, Error> {
        match self {
            TensorData::BF16 {
                shape,
                strides,
                offset,
                buffer,
            } => {
                if shape.len() < 2 {
                    return Err(error(
                        &span_none(),
                        "E_SHAPE",
                        "transpose2 requires rank-2 tensor",
                    ));
                }
                let mut new_shape = shape.clone();
                let mut new_strides = strides.clone();
                new_shape.swap(0, 1);
                new_strides.swap(0, 1);
                Ok(TensorData::BF16 {
                    shape: new_shape,
                    strides: new_strides,
                    offset: *offset,
                    buffer: buffer.clone(),
                })
            }
            _ => Err(error(
                &span_none(),
                "E_TYPE",
                "transpose2 only supports bf16 tensors",
            )),
        }
    }

    #[allow(dead_code)]
    pub(super) fn transpose2_fp16(&self) -> Result<Self, Error> {
        match self {
            TensorData::FP16 {
                shape,
                strides,
                offset,
                buffer,
            } => {
                if shape.len() < 2 {
                    return Err(error(
                        &span_none(),
                        "E_SHAPE",
                        "transpose2 requires rank-2 tensor",
                    ));
                }
                let mut new_shape = shape.clone();
                let mut new_strides = strides.clone();
                new_shape.swap(0, 1);
                new_strides.swap(0, 1);
                Ok(TensorData::FP16 {
                    shape: new_shape,
                    strides: new_strides,
                    offset: *offset,
                    buffer: buffer.clone(),
                })
            }
            _ => Err(error(
                &span_none(),
                "E_TYPE",
                "transpose2 only supports fp16 tensors",
            )),
        }
    }

    /// Reshape to `new_shape` (same element count). Requires a contiguous
    /// base or materializes a dense copy first. Returns a fresh view/no-copy
    /// when contiguous; otherwise a new owned dense tensor.
    pub(super) fn reshape_f64(&self, new_shape: Vec<usize>, span: &Span) -> Result<Self, Error> {
        match self {
            TensorData::F64 {
                buffer,
                offset,
                strides: _,
                shape: _,
            } => {
                let n = elements_of(&new_shape, span)?;
                if n != self.elements() {
                    return Err(error(span, "E_SHAPE", "reshape changes the element count"));
                }
                if self.is_contiguous() {
                    Ok(TensorData::F64 {
                        shape: new_shape.clone(),
                        strides: strides_of(&new_shape),
                        offset: *offset,
                        buffer: buffer.clone(),
                    })
                } else {
                    Self::fresh_f64(new_shape, self.to_dense_f64(span)?, span)
                }
            }
            _ => Err(error(span, "E_TYPE", "reshape only supports f64 tensors")),
        }
    }

    #[allow(dead_code)]
    pub(super) fn reshape_bf16(&self, new_shape: Vec<usize>, span: &Span) -> Result<Self, Error> {
        match self {
            TensorData::BF16 {
                buffer,
                offset,
                strides: _,
                shape: _,
            } => {
                let n = elements_of(&new_shape, span)?;
                if n != self.elements() {
                    return Err(error(span, "E_SHAPE", "reshape changes the element count"));
                }
                if self.is_contiguous() {
                    Ok(TensorData::BF16 {
                        shape: new_shape.clone(),
                        strides: strides_of(&new_shape),
                        offset: *offset,
                        buffer: buffer.clone(),
                    })
                } else {
                    Self::fresh_bf16(new_shape, self.to_dense_bf16(span)?, span)
                }
            }
            _ => Err(error(span, "E_TYPE", "reshape only supports bf16 tensors")),
        }
    }

    #[allow(dead_code)]
    pub(super) fn reshape_fp16(&self, new_shape: Vec<usize>, span: &Span) -> Result<Self, Error> {
        match self {
            TensorData::FP16 {
                buffer,
                offset,
                strides: _,
                shape: _,
            } => {
                let n = elements_of(&new_shape, span)?;
                if n != self.elements() {
                    return Err(error(span, "E_SHAPE", "reshape changes the element count"));
                }
                if self.is_contiguous() {
                    Ok(TensorData::FP16 {
                        shape: new_shape.clone(),
                        strides: strides_of(&new_shape),
                        offset: *offset,
                        buffer: buffer.clone(),
                    })
                } else {
                    Self::fresh_fp16(new_shape, self.to_dense_fp16(span)?, span)
                }
            }
            _ => Err(error(span, "E_TYPE", "reshape only supports fp16 tensors")),
        }
    }

    /// Return the raw f64 buffer slice (contiguous, offset 0) for device transfer.
    /// Only valid for contiguous f64 tensors at offset 0.
    #[allow(dead_code)]
    pub(super) fn as_f64_slice(&self) -> Option<&[f64]> {
        match self {
            TensorData::F64 { buffer, offset, .. } if *offset == 0 && self.is_contiguous() => {
                Some(&buffer[..])
            }
            _ => None,
        }
    }

    /// Return the raw u16 buffer slice (contiguous, offset 0) for device transfer.
    #[allow(dead_code)]
    pub(super) fn as_u16_slice(&self) -> Option<&[u16]> {
        match self {
            TensorData::BF16 { buffer, offset, .. } | TensorData::FP16 { buffer, offset, .. }
                if *offset == 0 && self.is_contiguous() =>
            {
                match self {
                    TensorData::BF16 { buffer, .. } => Some(&buffer[..]),
                    TensorData::FP16 { buffer, .. } => Some(&buffer[..]),
                    _ => unreachable!(),
                }
            }
            _ => None,
        }
    }
}

/// Span helper for methods that don't have a span available (transpose2).
pub(super) fn span_none() -> Span {
    Span { start: 0, end: 0 }
}

pub(super) fn span_none_ref() -> &'static Span {
    &Span { start: 0, end: 0 }
}

/// Checked area for the legacy rank-2 helpers (kept for existing callers).
pub(super) fn area(rows: usize, cols: usize, span: &Span) -> Result<usize, Error> {
    elements_of(&[rows, cols], span)
}

pub(super) fn product_area(
    left: (usize, usize),
    right: (usize, usize),
    span: &Span,
) -> Result<usize, Error> {
    let (m, k) = left;
    let (j, n) = right;
    use crate::shape::{require_equal, Dimension::Known, Equality};
    if require_equal(Known(k), Known(j)) != Equality::Proven {
        return Err(error(
            span,
            "E_SHAPE",
            format!("[{m}, {k}] @ [{j}, {n}]: inner dimensions {k} and {j} are incompatible"),
        ));
    }
    area(m, n, span)
}

pub(super) fn allocate(size: usize, span: &Span) -> Result<Vec<f64>, Error> {
    size.checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| error(span, "E_ALLOCATION", "allocation byte size overflow"))?;
    if size > MAX_ELEMENTS {
        return Err(error(
            span,
            "E_LIMIT",
            "tensor allocation exceeds element limit or overflows",
        ));
    }
    let mut data = Vec::new();
    data.try_reserve_exact(size)
        .map_err(|_| error(span, "E_ALLOCATION", "tensor allocation failed"))?;
    data.resize(size, 0.0);
    Ok(data)
}

pub(super) fn allocate_bf16(size: usize, span: &Span) -> Result<Vec<u16>, Error> {
    size.checked_mul(std::mem::size_of::<u16>())
        .ok_or_else(|| error(span, "E_ALLOCATION", "allocation byte size overflow"))?;
    if size > MAX_ELEMENTS {
        return Err(error(
            span,
            "E_LIMIT",
            "tensor allocation exceeds element limit or overflows",
        ));
    }
    let mut data = Vec::new();
    data.try_reserve_exact(size)
        .map_err(|_| error(span, "E_ALLOCATION", "tensor allocation failed"))?;
    data.resize(size, 0);
    Ok(data)
}

pub(super) fn allocate_fp16(size: usize, span: &Span) -> Result<Vec<u16>, Error> {
    allocate_bf16(size, span)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn buffer_allocator_defends_the_final_reservation_boundary() {
        let span = Span::default();
        assert_eq!(
            allocate(MAX_ELEMENTS + 1, &span).unwrap_err().code,
            "E_LIMIT"
        );
        assert_eq!(
            allocate(usize::MAX, &span).unwrap_err().code,
            "E_ALLOCATION"
        );
        assert_eq!(area(1, MAX_ELEMENTS, &span).unwrap(), MAX_ELEMENTS);
        assert_eq!(
            product_area((MAX_ELEMENTS, 1), (1, 2), &span)
                .unwrap_err()
                .code,
            "E_LIMIT"
        );
    }

    #[test]
    fn view_shares_buffer_and_set_copies_on_write() {
        let span = Span::default();
        let base =
            TensorData::fresh_f64(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &span).unwrap();
        let view = base.view_f64(1, 2, &span).unwrap();
        assert_eq!(view.shape(), vec![2, 2]);
        assert_eq!(view.to_dense_f64(&span).unwrap(), vec![3.0, 4.0, 5.0, 6.0]);
        // writing the view must not mutate the base (clone-on-write)
        let mut view = view;
        view.set_f64(0, 99.0, &span).unwrap();
        assert_eq!(view.to_dense_f64(&span).unwrap(), vec![99.0, 4.0, 5.0, 6.0]);
        assert_eq!(
            base.to_dense_f64(&span).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
        assert!(base.view_f64(2, 2, &span).is_err());
        assert!(base.view_f64(0, 0, &span).is_err());
    }

    #[test]
    fn reshape_and_transpose_views() {
        let span = Span::default();
        let t =
            TensorData::fresh_f64(vec![2, 3], (0..6).map(|i| i as f64).collect(), &span).unwrap();
        let r = t.reshape_f64(vec![3, 2], &span).unwrap();
        assert_eq!(
            r.to_dense_f64(&span).unwrap(),
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        );
        assert!(t.reshape_f64(vec![4, 2], &span).is_err());
        let tr = t.transpose2_f64().unwrap();
        assert_eq!(tr.shape(), vec![3, 2]);
        assert_eq!(
            tr.to_dense_f64(&span).unwrap(),
            vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
        );
        assert!(TensorData::fresh_f64(vec![0], vec![], &span).is_err());
        assert!(TensorData::fresh_f64(vec![2, 2, 2, 2, 2], vec![0.0; 32], &span).is_err());
    }

    #[test]
    fn bf16_tensor_roundtrip() {
        let span = Span::default();
        let data: Vec<u16> = (0..6).map(|i| i as u16).collect();
        let t = TensorData::fresh_bf16(vec![2, 3], data.clone(), &span).unwrap();
        assert_eq!(t.dtype(), TensorDtype::BF16);
        assert_eq!(t.rank(), 2);
        assert_eq!(t.to_dense_bf16(&span).unwrap(), data);
        let tr = t.transpose2_bf16().unwrap();
        assert_eq!(tr.shape(), vec![3, 2]);
        let r = tr.reshape_bf16(vec![6], &span).unwrap();
        assert_eq!(r.shape(), vec![6]);
        assert_eq!(r.to_dense_bf16(&span).unwrap(), vec![0, 3, 1, 4, 2, 5]);
    }

    #[test]
    fn fp16_tensor_roundtrip() {
        let span = Span::default();
        let data: Vec<u16> = (0..6).map(|i| i as u16).collect();
        let t = TensorData::fresh_fp16(vec![2, 3], data.clone(), &span).unwrap();
        assert_eq!(t.dtype(), TensorDtype::FP16);
        assert_eq!(t.rank(), 2);
        assert_eq!(t.to_dense_fp16(&span).unwrap(), data);
        let tr = t.transpose2_fp16().unwrap();
        assert_eq!(tr.shape(), vec![3, 2]);
        let r = tr.reshape_fp16(vec![6], &span).unwrap();
        assert_eq!(r.shape(), vec![6]);
        assert_eq!(r.to_dense_fp16(&span).unwrap(), vec![0, 3, 1, 4, 2, 5]);
    }

    #[test]
    fn dynamic_rank_bf16_view() {
        let span = Span::default();
        let data: Vec<u16> = (0..24).map(|i| i as u16).collect();
        let t = TensorData::fresh_bf16(vec![2, 3, 4], data.clone(), &span).unwrap();
        assert_eq!(t.rank(), 3);
        let view = t.view_bf16(0, 1, &span).unwrap();
        assert_eq!(view.shape(), vec![1, 3, 4]);
        assert_eq!(view.to_dense_bf16(&span).unwrap(), data[0..12].to_vec());
    }

    #[test]
    fn dynamic_rank_fp16_view() {
        let span = Span::default();
        let data: Vec<u16> = (0..24).map(|i| i as u16).collect();
        let t = TensorData::fresh_fp16(vec![2, 3, 4], data.clone(), &span).unwrap();
        assert_eq!(t.rank(), 3);
        let view = t.view_fp16(0, 1, &span).unwrap();
        assert_eq!(view.shape(), vec![1, 3, 4]);
        assert_eq!(view.to_dense_fp16(&span).unwrap(), data[0..12].to_vec());
    }
}
