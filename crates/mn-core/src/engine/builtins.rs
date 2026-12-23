//! Runtime primitives shared by the AST evaluator and bytecode dispatcher.
use super::{
    error, tensor,
    values::{Fuel, Value},
};
use crate::frontend::{Builtin, Error, Span, COLLECTION_LIMIT};
use std::rc::Rc;
type V<'a> = Value<'a>;
fn buffer<T>(len: usize, span: &Span) -> Result<Vec<T>, Error> {
    if len > COLLECTION_LIMIT {
        return Err(error(span, "E_LIMIT", "collection exceeds 4096 entries"));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| error(span, "E_ALLOCATION", "collection allocation failed"))?;
    Ok(out)
}
fn hardware_profile() -> &'static crate::hardware::HardwareProfile {
    static PROFILE: std::sync::OnceLock<crate::hardware::HardwareProfile> =
        std::sync::OnceLock::new();
    PROFILE.get_or_init(|| crate::hardware::detect(std::time::Duration::from_secs(5)))
}

pub(super) fn apply_on<'a>(
    op: Builtin,
    args: &[V<'a>],
    fuel: &mut Fuel,
    span: &Span,
    worker: Option<crate::engine::device::Worker<'_>>,
) -> Result<V<'a>, Error> {
    use Builtin::*;
    Ok(match (op, args) {
        (Assert, [V::Bool(true)]) => V::Unit,
        (Assert, [V::Bool(false)]) => return Err(error(span, "E_ASSERT", "assertion failed")),
        (ArrayLiteral, items) => {
            fuel.tick(items.len(), span)?;
            let mut data = buffer(items.len(), span)?;
            for x in items {
                if let V::Int(n) = x {
                    data.push(*n)
                } else {
                    return Err(error(span, "E_TYPE", "expected i64 array"));
                }
            }
            V::Seq(Rc::new(data))
        }
        (Vector, [V::Seq(v)]) => V::Seq(v.clone()),
        (Push, [V::Seq(v), V::Int(n)]) => {
            fuel.tick(v.len() + 1, span)?;
            let mut data = buffer(v.len() + 1, span)?;
            data.extend_from_slice(v);
            data.push(*n);
            V::Seq(Rc::new(data))
        }
        (Get, [V::Seq(v), V::Int(n)]) => {
            V::Maybe(usize::try_from(*n).ok().and_then(|i| v.get(i)).copied())
        }
        (Length, [V::Seq(v) | V::Set(v)]) => V::Int(v.len() as i64),
        (Length, [V::Map(v)]) => V::Int(v.len() as i64),
        (Range, [V::Int(n)]) => {
            let len =
                usize::try_from(*n).map_err(|_| error(span, "E_LIMIT", "invalid range length"))?;
            let mut v = buffer(len, span)?;
            fuel.tick(len, span)?;
            v.extend(0..*n);
            V::Seq(Rc::new(v))
        }
        (Fold, [V::Seq(v)]) => {
            fuel.tick(v.len(), span)?;
            V::Int(
                v.iter()
                    .try_fold(0i64, |a, b| a.checked_add(*b))
                    .ok_or_else(|| error(span, "E_OVERFLOW", "integer arithmetic overflow"))?,
            )
        }
        (ByteVec, []) => V::Bytes(Rc::default()),
        (ToBytes, [V::Seq(v)]) => {
            fuel.tick(v.len(), span)?;
            let mut out = buffer(v.len(), span)?;
            for n in v.iter() {
                out.push(
                    u8::try_from(*n).map_err(|_| error(span, "E_TYPE", "byte outside 0..=255"))?,
                );
            }
            V::Bytes(Rc::new(out))
        }
        (Push, [V::Bytes(v), V::Int(n)]) => {
            let byte =
                u8::try_from(*n).map_err(|_| error(span, "E_TYPE", "byte outside 0..=255"))?;
            fuel.tick(v.len() + 1, span)?;
            let mut out = buffer(v.len() + 1, span)?;
            out.extend_from_slice(v);
            out.push(byte);
            V::Bytes(Rc::new(out))
        }
        (Get, [V::Bytes(v), V::Int(i)]) => V::Maybe(
            usize::try_from(*i)
                .ok()
                .and_then(|i| v.get(i))
                .copied()
                .map(i64::from),
        ),
        (Length, [V::Bytes(v)]) => V::Int(v.len() as i64),
        (FromBytes, [V::Bytes(v)]) => {
            fuel.tick(v.len(), span)?;
            V::Str(
                std::str::from_utf8(v)
                    .map_err(|_| error(span, "E_TYPE", "invalid UTF-8"))?
                    .to_owned()
                    .into(),
            )
        }
        (Args, []) => V::Bytes(super::host::args()),
        (Exit, [V::Int(code)]) => return Err(error(span, "E_EXIT", code.to_string())),
        (ReadFile, [V::Str(path)]) => {
            fuel.tick(COLLECTION_LIMIT, span)?;
            V::Bytes(Rc::new(super::host::read(path, span)?))
        }
        (WriteFile, [V::Str(path), V::Bytes(v)]) => {
            fuel.tick(COLLECTION_LIMIT, span)?;
            super::host::write(path, v, span)?;
            V::Bool(true)
        }
        (StrMap, []) => V::StrMap(Rc::default()),
        (Length, [V::StrMap(v)]) => V::Int(v.len() as i64),
        (Put, [V::StrMap(v), V::Str(k), V::Int(value)]) => {
            fuel.tick(k.len(), span)?;
            fuel.tick(v.len() + 1, span)?;
            let idx = v.binary_search_by(|p| p.0.as_ref().cmp(k.as_ref()));
            let mut out = buffer(v.len() + usize::from(idx.is_err()), span)?;
            out.extend_from_slice(v);
            match idx {
                Ok(i) => out[i].1 = *value,
                Err(i) => out.insert(i, (Rc::from(k.as_ref()), *value)),
            };
            V::StrMap(Rc::new(out))
        }
        (Lookup, [V::StrMap(v), V::Str(k)]) => {
            fuel.tick(k.len(), span)?;
            V::Maybe(
                v.binary_search_by(|p| p.0.as_ref().cmp(k.as_ref()))
                    .ok()
                    .map(|i| v[i].1),
            )
        }
        (MapNew, []) => V::Map(Rc::default()),
        (Put, [V::Map(v), V::Int(k), V::Int(value)]) => {
            let idx = v.binary_search_by_key(k, |p| p.0);
            fuel.tick(v.len() + 1, span)?;
            let mut out = buffer(v.len() + usize::from(idx.is_err()), span)?;
            out.extend_from_slice(v);
            match idx {
                Ok(i) => out[i].1 = *value,
                Err(i) => out.insert(i, (*k, *value)),
            };
            V::Map(Rc::new(out))
        }
        (Lookup, [V::Map(v), V::Int(k)]) => {
            V::Maybe(v.binary_search_by_key(k, |p| p.0).ok().map(|i| v[i].1))
        }
        (SetNew, []) => V::Set(Rc::default()),
        (Insert, [V::Set(v), V::Int(k)]) => match v.binary_search(k) {
            Ok(_) => V::Set(v.clone()),
            Err(i) => {
                fuel.tick(v.len() + 1, span)?;
                let mut out = buffer(v.len() + 1, span)?;
                out.extend_from_slice(v);
                out.insert(i, *k);
                V::Set(Rc::new(out))
            }
        },
        (Contains, [V::Set(v), V::Int(k)]) => V::Bool(v.binary_search(k).is_ok()),
        (SomeInt, [V::Int(x)]) => V::Maybe(Some(*x)),
        (NoneInt, []) => V::Maybe(None),
        (Unwrap, [V::Maybe(x), V::Int(b)]) => V::Int(x.unwrap_or(*b)),
        (IsSome, [V::Maybe(x)]) => V::Bool(x.is_some()),
        (ErrorCode, [V::Outcome(x)]) => V::Maybe(x.err()),
        (CheckedDiv, [V::Int(a), V::Int(b)]) => V::Outcome(if *b == 0 {
            Err(1)
        } else {
            a.checked_div(*b).ok_or(2)
        }),
        (OkInt, [V::Int(x)]) => V::Outcome(Ok(*x)),
        (ErrInt, [V::Int(x)]) => V::Outcome(Err(*x)),
        (Recover, [V::Outcome(x), V::Int(b)]) => V::Int(x.unwrap_or(*b)),
        (IsOk, [V::Outcome(x)]) => V::Bool(x.is_ok()),
        (Bytes, [V::Str(s)]) => V::Int(s.len() as i64),
        (ByteAt, [V::Str(s), V::Int(i)]) => V::Maybe(
            usize::try_from(*i)
                .ok()
                .and_then(|i| s.as_bytes().get(i))
                .map(|b| i64::from(*b)),
        ),
        (Chars, [V::Str(s)]) => {
            fuel.tick(s.len(), span)?;
            V::Int(s.chars().count() as i64)
        }
        (Rows, [V::Tensor { rows, .. }]) => V::Int(*rows as i64),
        (Cols, [V::Tensor { cols, .. }]) => V::Int(*cols as i64),
        (Rows, [V::Dyn(t)]) => {
            if t.rank() != 2 {
                return Err(error(span, "E_SHAPE", "rows requires a rank-2 tensor"));
            }
            V::Int(t.shape()[0] as i64)
        }
        (Cols, [V::Dyn(t)]) => {
            if t.rank() != 2 {
                return Err(error(span, "E_SHAPE", "cols requires a rank-2 tensor"));
            }
            V::Int(t.shape()[1] as i64)
        }
        (Rank, [V::Dyn(t)]) => V::Int(t.rank() as i64),
        (Numel, [V::Dyn(t)]) => {
            fuel.tick(t.elements(), span)?;
            V::Int(t.elements() as i64)
        }
        (Dim, [V::Dyn(t), V::Int(axis)]) => {
            let a = usize::try_from(*axis)
                .ok()
                .filter(|a| *a < t.rank())
                .ok_or_else(|| error(span, "E_SHAPE", "tensor axis out of bounds"))?;
            V::Int(t.shape()[a] as i64)
        }
        (Dyn, [V::Tensor { rows, cols, data }]) => {
            fuel.tick(data.len(), span)?;
            V::Dyn(tensor::TensorData::fresh_f64(
                vec![*rows, *cols],
                data.clone(),
                span,
            )?)
        }
        // The second operand is a shape template: only its shape is read,
        // its element values are ignored (documented in SPEC.md).
        (Reshape, [V::Dyn(t), V::Dyn(shape)]) => {
            fuel.tick(t.elements(), span)?;
            V::Dyn(t.reshape_f64(shape.shape().to_vec(), span)?)
        }
        (View, [V::Dyn(t), V::Int(start), V::Int(count)]) => {
            let start = usize::try_from(*start)
                .map_err(|_| error(span, "E_SHAPE", "tensor view start out of bounds"))?;
            let count = usize::try_from(*count)
                .map_err(|_| error(span, "E_SHAPE", "tensor view count out of bounds"))?;
            V::Dyn(t.view_f64(start, count, span)?)
        }
        (TensorGet, [V::Dyn(t), V::Int(index)]) => {
            fuel.tick(1, span)?;
            let i = usize::try_from(*index)
                .map_err(|_| error(span, "E_SHAPE", "tensor index out of bounds"))?;
            V::Float(t.get_f64(i, span)?)
        }
        (Set, [V::Dyn(t), V::Int(index), V::Float(value)]) => {
            fuel.tick(t.elements(), span)?;
            let i = usize::try_from(*index)
                .map_err(|_| error(span, "E_SHAPE", "tensor index out of bounds"))?;
            let mut out = t.clone();
            out.set_f64(i, *value, span)?;
            V::Dyn(out)
        }
        (AdFill, [V::Dyn(t), V::Float(value)]) => {
            fuel.tick(t.elements(), span)?;
            let mut data = tensor::allocate(t.elements(), span)?;
            data.fill(*value);
            V::Dyn(tensor::TensorData::fresh_f64(
                t.shape().to_vec(),
                data,
                span,
            )?)
        }
        (AdCell, [V::Dyn(t), V::Int(index)]) => {
            fuel.tick(1, span)?;
            let i = usize::try_from(*index)
                .ok()
                .filter(|&i| i < t.elements())
                .ok_or_else(|| error(span, "E_AD_INDEX", "row-major tensor index out of bounds"))?;
            V::Float(t.get_f64(i, span)?)
        }
        (AdFill, [V::Tensor { rows, cols, .. }, V::Float(value)]) => {
            let count = tensor::area(*rows, *cols, span)?;
            fuel.tick(count, span)?;
            let mut data = tensor::allocate(count, span)?;
            data.fill(*value);
            V::Tensor {
                rows: *rows,
                cols: *cols,
                data,
            }
        }
        (AdCell, [V::Tensor { data, .. }, V::Int(index)]) => {
            fuel.tick(1, span)?;
            let value = usize::try_from(*index)
                .ok()
                .and_then(|i| data.get(i))
                .ok_or_else(|| error(span, "E_AD_INDEX", "row-major tensor index out of bounds"))?;
            V::Float(*value)
        }
        (Sum, [V::Dyn(t)]) => {
            fuel.tick(t.elements(), span)?;
            if let Some(device) = worker {
                // Rank-2 sums dispatch to the device sum kernel (opcode 6,
                // dense operands). Rank 1/3/4 dispatches to device sum kernels
                // for supported dtypes; rank above 4 is rejected by MAX_RANK.
                let dense = t.to_dense_f64(span)?;
                let mut total = [0.0];
                super::device::compute(
                    device,
                    [6, t.shape()[0], t.shape()[1], 1],
                    &dense,
                    &[],
                    &mut total,
                    span,
                )?;
                return Ok(V::Float(total[0]));
            }
            V::Float(t.to_dense_f64(span)?.iter().fold(0.0, |a, b| a + b))
        }
        (Sum, [V::Tensor { data, rows, cols }]) => {
            fuel.tick(data.len(), span)?;
            if let Some(path) = worker {
                let mut total = [0.0];
                super::device::compute(path, [6, *rows, *cols, 1], data, &[], &mut total, span)?;
                V::Float(total[0])
            } else {
                V::Float(data.iter().fold(0.0, |a, b| a + b))
            }
        }
        (Transpose, [V::Dyn(t)]) => {
            if t.rank() != 2 {
                return Err(error(span, "E_SHAPE", "transpose requires a rank-2 tensor"));
            }
            fuel.tick(t.elements(), span)?;
            if let Some(super::device::Worker::WebGpu(_)) = worker {
                // The portable (WebGPU) worker owns the transpose opcode (7,
                // one-shot MNG1). Densify first: worker needs contiguous f64.
                let dense = t.to_dense_f64(span)?;
                let mut out = tensor::allocate(dense.len(), span)?;
                super::device::compute(
                    worker.expect("checked"),
                    [7, t.shape()[0], t.shape()[1], 0],
                    &dense,
                    &[],
                    &mut out,
                    span,
                )?;
                return Ok(V::Dyn(tensor::TensorData::fresh_f64(
                    vec![t.shape()[1], t.shape()[0]],
                    out,
                    span,
                )?));
            }
            if let Some(device) = worker {
                return Err(device.device_error(
                    span,
                    "dynamic-rank tensor transpose has no CUDA kernel; run on CPU",
                ));
            }
            V::Dyn(t.transpose2_f64()?)
        }
        (Transpose, [V::Tensor { rows, cols, data }]) => {
            fuel.tick(data.len(), span)?;
            let mut out = tensor::allocate(data.len(), span)?;
            if let Some(device @ super::device::Worker::WebGpu(_)) = worker {
                super::device::compute(device, [7, *rows, *cols, 0], data, &[], &mut out, span)?;
            } else {
                for (i, x) in data.iter().enumerate() {
                    out[(i % cols) * rows + i / cols] = *x;
                }
            }
            V::Tensor {
                rows: *cols,
                cols: *rows,
                data: out,
            }
        }
        (Exp, [V::Float(x)]) => V::Float(x.exp()),
        (Log, [V::Float(x)]) => V::Float(x.ln()),
        (Sqrt, [V::Float(x)]) => V::Float(x.sqrt()),
        (HwAvx2, []) => V::Bool(hardware_profile().features.avx2),
        (HwFma, []) => V::Bool(hardware_profile().features.fma),
        (HwAvxVnni, []) => V::Bool(hardware_profile().features.avx_vnni),
        (HwCores, []) => V::Int(hardware_profile().logical_cores as i64),
        (HwGpuName, []) => V::Str(
            hardware_profile()
                .gpu
                .as_ref()
                .map(|g| g.0.clone())
                .unwrap_or_default()
                .into(),
        ),
        (HwNvcc, []) => V::Bool(hardware_profile().nvcc_present),
        (BitExtract, [V::Bytes(bytes), V::Int(bit_off), V::Int(width)]) => {
            if *bit_off < 0 || *width <= 0 || *width > 63 {
                return Ok(V::Maybe(None));
            }
            let start_bit = *bit_off as usize;
            let n_bits = *width as usize;
            let Some(end_bit) = start_bit.checked_add(n_bits) else {
                return Ok(V::Maybe(None));
            };
            let total_bits = bytes.len().saturating_mul(8);
            if end_bit > total_bits {
                return Ok(V::Maybe(None));
            }
            fuel.tick(n_bits, span)?;
            let mut acc: i64 = 0;
            for b_idx in start_bit..end_bit {
                let byte = bytes[b_idx / 8];
                let shift = 7 - (b_idx % 8);
                let bit = ((byte >> shift) & 1) as i64;
                acc = (acc << 1) | bit;
            }
            V::Maybe(Some(acc))
        }
        (BitSliceTail, [V::Bytes(bytes), V::Int(byte_off)]) => {
            if *byte_off < 0 {
                return Err(error(span, "E_TYPE", "byte offset must be non-negative"));
            }
            let off = (*byte_off as usize).min(bytes.len());
            fuel.tick(bytes.len() - off, span)?;
            let mut out = buffer(bytes.len() - off, span)?;
            out.extend_from_slice(&bytes[off..]);
            V::Bytes(Rc::new(out))
        }
        (MemStack, []) => V::Allocator(0),
        (MemArena, []) => V::Allocator(1),
        (MemHeap, []) => V::Allocator(2),
        (MemGpu, []) => V::Allocator(3),
        (MemRam, []) => V::Allocator(4),
        (MemAllocVec, [V::Allocator(_), V::Int(n)]) => {
            let len = usize::try_from(*n)
                .map_err(|_| error(span, "E_ALLOCATOR", "allocation length must be non-negative"))?;
            let mut data = buffer(len, span)?;
            fuel.tick(len, span)?;
            data.resize(len, 0);
            V::Seq(Rc::new(data))
        }
        _ => {
            return Err(error(
                span,
                "E_TYPE",
                "invalid standard operation arguments",
            ))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derivative_fill_spends_fuel_before_allocating() {
        let template = V::Tensor {
            rows: 1,
            cols: 2,
            data: vec![0.0; 2],
        };
        let span = Span { start: 8, end: 13 };
        let err = apply_on(
            Builtin::AdFill,
            &[template.clone(), V::Float(1.0)],
            &mut Fuel(1),
            &span,
            None,
        )
        .unwrap_err();
        assert_eq!((err.code, err.span), ("E_LIMIT", span));
    }
}
