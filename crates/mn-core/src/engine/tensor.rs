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

/// A runtime tensor: shared immutable buffer plus shape/strides/offset view.
///
/// Views are read-only slices of a base buffer created by [`TensorData::view`];
/// they never mutate the base (source values are immutable per SPEC). Writes
/// (`set`) clone-on-write through `Rc::make_mut`, so aliasing a base buffer
/// can never silently mutate another binding that shares it.
#[derive(Clone, Debug)]
pub(super) struct TensorData {
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub offset: usize,
    pub buffer: std::rc::Rc<Vec<f64>>,
}

impl TensorData {
    pub(super) fn fresh(shape: Vec<usize>, data: Vec<f64>, span: &Span) -> Result<Self, Error> {
        let n = elements_of(&shape, span)?;
        if data.len() != n {
            return Err(error(
                span,
                "E_SHAPE",
                "tensor data length does not match shape",
            ));
        }
        let strides = strides_of(&shape);
        Ok(Self {
            shape,
            strides,
            offset: 0,
            buffer: std::rc::Rc::new(data),
        })
    }

    pub(super) fn rank(&self) -> usize {
        self.shape.len()
    }

    pub(super) fn elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// Flat logical index -> buffer index.
    fn buffer_index(&self, flat: usize) -> usize {
        let mut rem = flat;
        let mut idx = self.offset;
        for a in (0..self.shape.len()).rev() {
            let coord = rem % self.shape[a];
            rem /= self.shape[a];
            idx += coord * self.strides[a];
        }
        idx
    }

    pub(super) fn get(&self, flat: usize, span: &Span) -> Result<f64, Error> {
        if flat >= self.elements() {
            return Err(error(span, "E_SHAPE", "tensor index out of bounds"));
        }
        Ok(self.buffer[self.buffer_index(flat)])
    }

    /// Write with clone-on-write: if the buffer is shared, copy it first so
    /// other bindings/views still see the old values (immutability preserved).
    /// The copy goes through the checked allocator, never an infallible clone.
    pub(super) fn set(&mut self, flat: usize, value: f64, span: &Span) -> Result<(), Error> {
        if flat >= self.elements() {
            return Err(error(span, "E_SHAPE", "tensor index out of bounds"));
        }
        let idx = self.buffer_index(flat);
        if std::rc::Rc::get_mut(&mut self.buffer).is_none() {
            let mut copy = allocate(self.buffer.len(), span)?;
            copy.copy_from_slice(&self.buffer);
            self.buffer = std::rc::Rc::new(copy);
        }
        std::rc::Rc::get_mut(&mut self.buffer).expect("unique after COW")[idx] = value;
        Ok(())
    }

    /// Dense row-major copy of the logical elements, through the checked
    /// allocator so a failed reservation is `E_ALLOCATION`, not an abort.
    pub(super) fn to_dense(&self, span: &Span) -> Result<Vec<f64>, Error> {
        let n = self.elements();
        let mut out = allocate(n, span)?;
        if self.is_contiguous() {
            let start = self.offset;
            out.copy_from_slice(&self.buffer[start..start + n]);
        } else {
            for (flat, cell) in out.iter_mut().enumerate() {
                *cell = self.buffer[self.buffer_index(flat)];
            }
        }
        Ok(out)
    }

    pub(super) fn is_contiguous(&self) -> bool {
        self.strides == strides_of(&self.shape)
    }

    /// Sub-view along axis 0: rows `start..start+count` of a rank>=1 tensor.
    /// The view shares the base buffer (read-only sharing). Bounds checked.
    pub(super) fn view(
        &self,
        start: usize,
        count: usize,
        span: &Span,
    ) -> Result<TensorData, Error> {
        if self.shape.is_empty() {
            return Err(error(span, "E_SHAPE", "cannot view a scalar tensor"));
        }
        let dim0 = self.shape[0];
        let end = start
            .checked_add(count)
            .ok_or_else(|| error(span, "E_LIMIT", "tensor view range overflow"))?;
        if count == 0 || end > dim0 {
            return Err(error(span, "E_SHAPE", "tensor view range out of bounds"));
        }
        let mut shape = self.shape.clone();
        shape[0] = count;
        Ok(TensorData {
            shape,
            strides: self.strides.clone(),
            offset: self.offset + start * self.strides[0],
            buffer: self.buffer.clone(),
        })
    }

    /// Transpose first two axes (rank-2 path used by std::tensor::transpose).
    pub(super) fn transpose2(&self) -> TensorData {
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        shape.swap(0, 1);
        strides.swap(0, 1);
        TensorData {
            shape,
            strides,
            offset: self.offset,
            buffer: self.buffer.clone(),
        }
    }

    /// Reshape to `new_shape` (same element count). Requires a contiguous
    /// base or materializes a dense copy first. Returns a fresh view/no-copy
    /// when contiguous; otherwise a new owned dense tensor.
    pub(super) fn reshape(&self, new_shape: Vec<usize>, span: &Span) -> Result<TensorData, Error> {
        let n = elements_of(&new_shape, span)?;
        if n != self.elements() {
            return Err(error(span, "E_SHAPE", "reshape changes the element count"));
        }
        if self.is_contiguous() {
            Ok(TensorData {
                shape: new_shape.clone(),
                strides: strides_of(&new_shape),
                offset: self.offset,
                buffer: self.buffer.clone(),
            })
        } else {
            TensorData::fresh(new_shape, self.to_dense(span)?, span)
        }
    }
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
            TensorData::fresh(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &span).unwrap();
        let view = base.view(1, 2, &span).unwrap();
        assert_eq!(view.shape, vec![2, 2]);
        assert_eq!(view.to_dense(&span).unwrap(), vec![3.0, 4.0, 5.0, 6.0]);
        // writing the view must not mutate the base (clone-on-write)
        let mut view = view;
        view.set(0, 99.0, &span).unwrap();
        assert_eq!(view.to_dense(&span).unwrap(), vec![99.0, 4.0, 5.0, 6.0]);
        assert_eq!(
            base.to_dense(&span).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
        assert!(base.view(2, 2, &span).is_err());
        assert!(base.view(0, 0, &span).is_err());
    }

    #[test]
    fn reshape_and_transpose_views() {
        let span = Span::default();
        let t = TensorData::fresh(vec![2, 3], (0..6).map(|i| i as f64).collect(), &span).unwrap();
        let r = t.reshape(vec![3, 2], &span).unwrap();
        assert_eq!(
            r.to_dense(&span).unwrap(),
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        );
        assert!(t.reshape(vec![4, 2], &span).is_err());
        let tr = t.transpose2();
        assert_eq!(tr.shape, vec![3, 2]);
        assert_eq!(
            tr.to_dense(&span).unwrap(),
            vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
        );
        assert!(TensorData::fresh(vec![0], vec![], &span).is_err());
        assert!(TensorData::fresh(vec![2, 2, 2, 2, 2], vec![0.0; 32], &span).is_err());
    }
}
