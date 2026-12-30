//! N-D Tensor IR (TIR) shape solver, broadcasting, batched matmul, reduction, and stride checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dimension {
    Known(usize),
    Symbol { binder: usize, axis: usize },
    Runtime { value: usize, axis: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Equality {
    Proven,
    Contradiction,
    Guard(Dimension, Dimension),
}

pub fn require_equal(left: Dimension, right: Dimension) -> Equality {
    use Dimension::Known;
    match (left, right) {
        (Known(0), _) | (_, Known(0)) => Equality::Contradiction,
        _ if left == right => Equality::Proven,
        (Known(_), Known(_)) => Equality::Contradiction,
        _ => Equality::Guard(left, right),
    }
}

/// Arbitrary-rank N-D shape specification supporting static and symbolic axes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShapeIR {
    pub dims: Vec<Dimension>,
}

impl ShapeIR {
    pub fn static_shape(dims: Vec<usize>) -> Result<Self, String> {
        if dims.contains(&0) {
            return Err("E_SHAPE: tensor dimensions must be positive".into());
        }
        Ok(Self {
            dims: dims.into_iter().map(Dimension::Known).collect(),
        })
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Return concrete element count if every axis is statically known.
    pub fn static_numel(&self) -> Option<usize> {
        let mut prod = 1usize;
        for d in &self.dims {
            match *d {
                Dimension::Known(v) => prod = prod.checked_mul(v)?,
                _ => return None,
            }
        }
        Some(prod)
    }

    pub fn as_static(&self) -> Option<Vec<usize>> {
        self.dims
            .iter()
            .map(|d| match *d {
                Dimension::Known(v) => Some(v),
                _ => None,
            })
            .collect()
    }

    pub fn contiguous_strides(&self) -> Option<Vec<usize>> {
        let dims = self.as_static()?;
        Some(compute_strides(&dims))
    }
}

/// Row-major contiguous element strides for any rank (empty slice -> empty strides).
pub fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![0usize; shape.len()];
    let mut acc = 1usize;
    for i in (0..shape.len()).rev() {
        strides[i] = acc;
        acc = acc.saturating_mul(shape[i]);
    }
    strides
}

/// Right-aligned NumPy-style broadcasting for arbitrary-rank shapes (symbolic or static).
pub fn broadcast_shape_ir(lhs: &ShapeIR, rhs: &ShapeIR) -> Result<ShapeIR, String> {
    let max_rank = lhs.dims.len().max(rhs.dims.len());
    let mut out = Vec::with_capacity(max_rank);
    for i in 0..max_rank {
        let l = i
            .checked_sub(max_rank - lhs.dims.len())
            .map(|idx| lhs.dims[idx])
            .unwrap_or(Dimension::Known(1));
        let r = i
            .checked_sub(max_rank - rhs.dims.len())
            .map(|idx| rhs.dims[idx])
            .unwrap_or(Dimension::Known(1));
        let dim = match (l, r) {
            (Dimension::Known(0), _) | (_, Dimension::Known(0)) => {
                return Err("E_SHAPE: zero-sized broadcast axis".into())
            }
            (Dimension::Known(1), other) | (other, Dimension::Known(1)) => other,
            _ if l == r => l,
            (Dimension::Known(a), Dimension::Known(b)) => {
                return Err(format!("E_SHAPE: cannot broadcast axis {a} with {b}"));
            }
            (a, b) => {
                return Err(format!(
                    "E_SHAPE: unverified symbolic broadcast {a:?} vs {b:?}"
                ));
            }
        };
        out.push(dim);
    }
    Ok(ShapeIR { dims: out })
}

/// Concrete right-aligned broadcasting helper for N-D tensors.
pub fn broadcast_shapes(lhs: &[usize], rhs: &[usize]) -> Result<Vec<usize>, String> {
    let a = ShapeIR::static_shape(lhs.to_vec())?;
    let b = ShapeIR::static_shape(rhs.to_vec())?;
    let out = broadcast_shape_ir(&a, &b)?;
    out.as_static()
        .ok_or_else(|| "E_SHAPE: expected static broadcast shape".into())
}

/// Batched N-D matmul shape rule: `[..., M, K] @ [..., K, N] -> [..., M, N]`.
pub fn matmul_shapes(lhs: &[usize], rhs: &[usize]) -> Result<Vec<usize>, String> {
    if lhs.len() < 2 || rhs.len() < 2 {
        return Err("E_SHAPE: matmul requires rank >= 2".into());
    }
    let m = lhs[lhs.len() - 2];
    let k1 = lhs[lhs.len() - 1];
    let k2 = rhs[rhs.len() - 2];
    let n = rhs[rhs.len() - 1];
    if k1 != k2 {
        return Err(format!(
            "E_SHAPE: matmul inner dimensions {k1} and {k2} mismatch"
        ));
    }
    let mut batch = broadcast_shapes(&lhs[..lhs.len() - 2], &rhs[..rhs.len() - 2])?;
    batch.push(m);
    batch.push(n);
    Ok(batch)
}

/// Reduction shape along optional axis (keeping reduced axis at 1 when `keepdim` is true).
pub fn reduction_shape(
    shape: &[usize],
    axis: Option<usize>,
    keepdim: bool,
) -> Result<Vec<usize>, String> {
    if shape.contains(&0) {
        return Err("E_SHAPE: zero dimension".into());
    }
    match axis {
        None => Ok(if keepdim {
            vec![1; shape.len()]
        } else {
            vec![1]
        }),
        Some(ax) if ax < shape.len() => {
            let mut out = shape.to_vec();
            if keepdim {
                out[ax] = 1;
            } else {
                out.remove(ax);
                if out.is_empty() {
                    out.push(1);
                }
            }
            Ok(out)
        }
        Some(ax) => Err(format!(
            "E_SHAPE: reduction axis {ax} out of bounds for rank {}",
            shape.len()
        )),
    }
}

/// Checked validation for an arbitrary-rank strided tensor view.
pub fn validate_strided_layout(
    shape: &[usize],
    strides: &[usize],
    offset: usize,
    backing_len: usize,
) -> Result<usize, String> {
    if shape.is_empty() || shape.len() != strides.len() {
        return Err("E_SHAPE: shape and strides rank mismatch".into());
    }
    let mut max_index = offset;
    let mut numel = 1usize;
    for (&dim, &stride) in shape.iter().zip(strides.iter()) {
        if dim == 0 {
            return Err("E_SHAPE: dimension must be positive".into());
        }
        numel = numel
            .checked_mul(dim)
            .ok_or_else(|| "E_LIMIT: tensor numel overflow".to_owned())?;
        let reach = (dim - 1)
            .checked_mul(stride)
            .ok_or_else(|| "E_LIMIT: stride offset overflow".to_owned())?;
        max_index = max_index
            .checked_add(reach)
            .ok_or_else(|| "E_LIMIT: view index overflow".to_owned())?;
    }
    if max_index >= backing_len {
        return Err(format!(
            "E_SHAPE: strided view reaches index {max_index} >= backing len {backing_len}"
        ));
    }
    Ok(numel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nd_broadcast_and_batched_matmul() {
        assert_eq!(
            broadcast_shapes(&[2, 1, 4], &[3, 4]).unwrap(),
            vec![2, 3, 4]
        );
        assert!(broadcast_shapes(&[2, 3], &[2, 4]).is_err());
        assert_eq!(
            matmul_shapes(&[2, 1, 3, 4], &[5, 4, 6]).unwrap(),
            vec![2, 5, 3, 6]
        );
        assert!(matmul_shapes(&[2, 3], &[4, 5]).is_err());
        assert_eq!(
            reduction_shape(&[2, 3, 4], Some(1), true).unwrap(),
            vec![2, 1, 4]
        );
        assert_eq!(
            reduction_shape(&[2, 3, 4], Some(1), false).unwrap(),
            vec![2, 4]
        );
        assert_eq!(validate_strided_layout(&[3, 2], &[1, 3], 0, 6).unwrap(), 6);
        assert!(validate_strided_layout(&[3, 2], &[1, 3], 1, 6).is_err());
    }

    #[test]
    fn symbolic_broadcast_checks() {
        let b = Dimension::Symbol { binder: 0, axis: 0 };
        let k = Dimension::Known(1);
        let lhs = ShapeIR { dims: vec![b, k] };
        let rhs = ShapeIR {
            dims: vec![Dimension::Known(8)],
        };
        let out = broadcast_shape_ir(&lhs, &rhs).unwrap();
        assert_eq!(out.dims, vec![b, Dimension::Known(8)]);
        assert_eq!(require_equal(b, b), Equality::Proven);
        assert_eq!(
            require_equal(Dimension::Known(2), Dimension::Known(3)),
            Equality::Contradiction
        );
    }
}
