//! Runtime primitives shared by the AST evaluator and bytecode dispatcher.
use super::{
    error, tensor,
    values::{Fuel, Value},
};
use crate::frontend::{Builtin, Error, Span, COLLECTION_LIMIT};
use std::rc::Rc;
type V<'a> = Value<'a>;
fn buffer<T>(len: usize, span: &Span) -> Result<Vec<T>, Error> {
    let limit = super::host::active_collection_limit();
    if len > limit {
        return Err(error(span, "E_LIMIT", "collection exceeds limit"));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| error(span, "E_ALLOCATION", "collection allocation failed"))?;
    Ok(out)
}
fn monotonic_ns() -> i64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
    elapsed.as_nanos().min(i64::MAX as u128) as i64
}
fn unix_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis().min(i64::MAX as u128) as i64)
        .unwrap_or(0)
}
fn entropy_i64() -> i64 {
    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            let mut buf = [0u8; 8];
            if f.read_exact(&mut buf).is_ok() {
                return i64::from_le_bytes(buf);
            }
        }
    }
    // Deterministic fallback when OS entropy device is unavailable.
    let mut z =
        (monotonic_ns() as u64) ^ (std::process::id() as u64).wrapping_mul(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    (z ^ (z >> 31)) as i64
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
        (SetAt, [V::Seq(v), V::Int(i), V::Int(n)]) => {
            let idx = usize::try_from(*i)
                .ok()
                .filter(|&k| k < v.len())
                .ok_or_else(|| error(span, "E_INDEX", "vector index out of bounds"))?;
            fuel.tick(v.len(), span)?;
            let mut data = buffer(v.len(), span)?;
            data.extend_from_slice(v);
            data[idx] = *n;
            V::Seq(Rc::new(data))
        }
        (Append, [V::Seq(a), V::Seq(b)]) => {
            let total = a
                .len()
                .checked_add(b.len())
                .ok_or_else(|| error(span, "E_LIMIT", "collection exceeds limit"))?;
            fuel.tick(total, span)?;
            let mut data = buffer(total, span)?;
            data.extend_from_slice(a);
            data.extend_from_slice(b);
            V::Seq(Rc::new(data))
        }
        (Slice, [V::Seq(v), V::Int(start), V::Int(end)]) => {
            let s = usize::try_from(*start)
                .map_err(|_| error(span, "E_INDEX", "slice start out of bounds"))?;
            let e = usize::try_from(*end)
                .map_err(|_| error(span, "E_INDEX", "slice end out of bounds"))?;
            if s > e || e > v.len() {
                return Err(error(span, "E_INDEX", "slice range out of bounds"));
            }
            fuel.tick(e - s, span)?;
            let mut data = buffer(e - s, span)?;
            data.extend_from_slice(&v[s..e]);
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
        (SetAt, [V::Bytes(v), V::Int(i), V::Int(n)]) => {
            let idx = usize::try_from(*i)
                .ok()
                .filter(|&k| k < v.len())
                .ok_or_else(|| error(span, "E_INDEX", "byte vector index out of bounds"))?;
            let byte =
                u8::try_from(*n).map_err(|_| error(span, "E_TYPE", "byte outside 0..=255"))?;
            fuel.tick(v.len(), span)?;
            let mut out = buffer(v.len(), span)?;
            out.extend_from_slice(v);
            out[idx] = byte;
            V::Bytes(Rc::new(out))
        }
        (Append, [V::Bytes(a), V::Bytes(b)]) => {
            let total = a
                .len()
                .checked_add(b.len())
                .ok_or_else(|| error(span, "E_LIMIT", "collection exceeds limit"))?;
            fuel.tick(total, span)?;
            let mut out = buffer(total, span)?;
            out.extend_from_slice(a);
            out.extend_from_slice(b);
            V::Bytes(Rc::new(out))
        }
        (Slice, [V::Bytes(v), V::Int(start), V::Int(end)]) => {
            let s = usize::try_from(*start)
                .map_err(|_| error(span, "E_INDEX", "slice start out of bounds"))?;
            let e = usize::try_from(*end)
                .map_err(|_| error(span, "E_INDEX", "slice end out of bounds"))?;
            if s > e || e > v.len() {
                return Err(error(span, "E_INDEX", "slice range out of bounds"));
            }
            fuel.tick(e - s, span)?;
            let mut out = buffer(e - s, span)?;
            out.extend_from_slice(&v[s..e]);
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
            fuel.tick(1, span)?;
            V::Bytes(Rc::new(super::host::read(path, span)?))
        }
        (WriteFile, [V::Str(path), V::Bytes(v)]) => {
            fuel.tick(1, span)?;
            super::host::write(path, v, span)?;
            V::Bool(true)
        }
        (FileExists, [V::Str(path)]) => {
            fuel.tick(1, span)?;
            V::Bool(super::host::exists(path, span)?)
        }
        (RemoveFile, [V::Str(path)]) => {
            fuel.tick(1, span)?;
            V::Bool(super::host::remove(path, span)?)
        }
        (MakeDir, [V::Str(path)]) => {
            fuel.tick(1, span)?;
            V::Bool(super::host::mkdir(path, span)?)
        }
        (MonotonicNs, []) => V::Int(monotonic_ns()),
        (UnixMs, []) => V::Int(unix_ms()),
        (OsRandom, []) => V::Int(entropy_i64()),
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
            let len = usize::try_from(*n).map_err(|_| {
                error(
                    span,
                    "E_ALLOCATOR",
                    "allocation length must be non-negative",
                )
            })?;
            let mut data = buffer(len, span)?;
            fuel.tick(len, span)?;
            data.resize(len, 0);
            V::Seq(Rc::new(data))
        }
        (SimdSplat4, [V::Float(x)]) => V::Simd(vec![*x; 4]),
        (SimdVec4, [V::Float(a), V::Float(b), V::Float(c), V::Float(d)]) => {
            V::Simd(vec![*a, *b, *c, *d])
        }
        (SimdDot, [V::Simd(a), V::Simd(b)]) => {
            if a.len() != b.len() {
                return Err(error(span, "E_SHAPE", "SIMD lane mismatch"));
            }
            let acc = a.iter().zip(b.iter()).fold(0.0_f64, |s, (x, y)| s + x * y);
            V::Float(acc)
        }
        (SimdSum, [V::Simd(a)]) => V::Float(a.iter().copied().fold(0.0_f64, |s, x| s + x)),
        (SimdFma, [V::Simd(a), V::Simd(b), V::Simd(c)]) => {
            if a.len() != b.len() || b.len() != c.len() {
                return Err(error(span, "E_SHAPE", "SIMD lane mismatch"));
            }
            let out = a
                .iter()
                .zip(b.iter())
                .zip(c.iter())
                .map(|((x, y), z)| x * y + z)
                .collect();
            V::Simd(out)
        }
        (ChanNew, []) => V::Channel(std::sync::Arc::new((
            std::sync::Mutex::new(std::collections::VecDeque::new()),
            std::sync::Condvar::new(),
            std::sync::atomic::AtomicBool::new(false),
        ))),
        (ChanSend, [V::Channel(ch), V::Int(val)]) => {
            if ch.2.load(std::sync::atomic::Ordering::Acquire) {
                V::Bool(false)
            } else {
                let mut q =
                    ch.0.lock()
                        .map_err(|_| error(span, "E_SYNC", "channel lock poisoned"))?;
                if q.len() >= COLLECTION_LIMIT {
                    return Err(error(
                        span,
                        "E_LIMIT",
                        "channel buffer exceeded 4096 entries",
                    ));
                }
                q.push_back(*val);
                ch.1.notify_one();
                V::Bool(true)
            }
        }
        (ChanRecv, [V::Channel(ch)]) => {
            let q =
                ch.0.lock()
                    .map_err(|_| error(span, "E_SYNC", "channel lock poisoned"))?;
            let mut q = q;
            V::Maybe(q.pop_front())
        }
        (ChanClose, [V::Channel(ch)]) => {
            ch.2.store(true, std::sync::atomic::Ordering::Release);
            ch.1.notify_all();
            V::Unit
        }
        (JsonValidate, [V::Str(raw)]) => V::Bool(json_is_valid(raw)),
        (JsonGetI64, [V::Str(raw), V::Str(key)]) => V::Maybe(json_extract_i64(raw, key)),
        (JsonGetStr, [V::Str(raw), V::Str(key)]) => {
            V::Str(json_extract_str(raw, key).unwrap_or_default().into())
        }
        (AiRenderPrompt, [V::Str(role), V::Str(task), V::Str(input)]) => {
            V::Str(format!("[ROLE: {role}]\n[TASK: {task}]\n[INPUT: {input}]").into())
        }
        (StopGrad, [val]) => val.clone(),
        (Sha256, [V::Str(s)]) => V::Str(crate::crypto::sha256_hex(s.as_bytes()).into()),
        (Sha512, [V::Str(s)]) => V::Str(crate::crypto::sha512_hex(s.as_bytes()).into()),
        (HmacSha256, [V::Str(k), V::Str(m)]) => {
            V::Str(crate::crypto::hmac_sha256_hex(k.as_bytes(), m.as_bytes()).into())
        }
        (Ed25519Pubkey, [V::Str(seed_hex)]) => {
            let bytes = crate::crypto::hex_decode(seed_hex)
                .map_err(|e| error(span, "E_TYPE", format!("invalid ed25519 seed hex: {e}")))?;
            let seed: [u8; 32] = bytes
                .try_into()
                .map_err(|_| error(span, "E_TYPE", "ed25519 seed must be 32 bytes"))?;
            V::Str(crate::crypto::hex_encode(&crate::crypto::ed25519_pubkey(&seed)).into())
        }
        (Ed25519Sign, [V::Str(seed_hex), V::Str(msg)]) => {
            let bytes = crate::crypto::hex_decode(seed_hex)
                .map_err(|e| error(span, "E_TYPE", format!("invalid ed25519 seed hex: {e}")))?;
            let seed: [u8; 32] = bytes
                .try_into()
                .map_err(|_| error(span, "E_TYPE", "ed25519 seed must be 32 bytes"))?;
            V::Str(
                crate::crypto::hex_encode(&crate::crypto::ed25519_sign(&seed, msg.as_bytes()))
                    .into(),
            )
        }
        (Ed25519Verify, [V::Str(pk_hex), V::Str(msg), V::Str(sig_hex)]) => {
            let pk_b = crate::crypto::hex_decode(pk_hex).unwrap_or_default();
            let sig_b = crate::crypto::hex_decode(sig_hex).unwrap_or_default();
            let (Ok(pk), Ok(sig)) = (<[u8; 32]>::try_from(pk_b), <[u8; 64]>::try_from(sig_b))
            else {
                return Ok(V::Bool(false));
            };
            V::Bool(crate::crypto::ed25519_verify(&pk, msg.as_bytes(), &sig))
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

fn json_skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') {
        *i += 1;
    }
}

fn json_parse_string(b: &[u8], i: &mut usize) -> Option<String> {
    if *b.get(*i)? != b'"' {
        return None;
    }
    *i += 1;
    let mut out = String::new();
    while *i < b.len() {
        let ch = b[*i];
        *i += 1;
        if ch == b'"' {
            return Some(out);
        }
        if ch == b'\\' {
            let esc = *b.get(*i)?;
            *i += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000C}'),
                _ => return None,
            }
        } else if ch < 0x20 {
            return None;
        } else if ch < 0x80 {
            out.push(ch as char);
        } else {
            let start = *i - 1;
            let rest = std::str::from_utf8(&b[start..]).ok()?;
            let c = rest.chars().next()?;
            out.push(c);
            *i = start + c.len_utf8();
        }
    }
    None
}

fn json_skip_value(b: &[u8], i: &mut usize, depth: usize) -> bool {
    if depth > 64 {
        return false;
    }
    json_skip_ws(b, i);
    let Some(&ch) = b.get(*i) else {
        return false;
    };
    match ch {
        b'"' => json_parse_string(b, i).is_some(),
        b'{' => {
            *i += 1;
            json_skip_ws(b, i);
            if b.get(*i) == Some(&b'}') {
                *i += 1;
                return true;
            }
            loop {
                json_skip_ws(b, i);
                if json_parse_string(b, i).is_none() {
                    return false;
                }
                json_skip_ws(b, i);
                if b.get(*i) != Some(&b':') {
                    return false;
                }
                *i += 1;
                if !json_skip_value(b, i, depth + 1) {
                    return false;
                }
                json_skip_ws(b, i);
                match b.get(*i) {
                    Some(b',') => *i += 1,
                    Some(b'}') => {
                        *i += 1;
                        return true;
                    }
                    _ => return false,
                }
            }
        }
        b'[' => {
            *i += 1;
            json_skip_ws(b, i);
            if b.get(*i) == Some(&b']') {
                *i += 1;
                return true;
            }
            loop {
                if !json_skip_value(b, i, depth + 1) {
                    return false;
                }
                json_skip_ws(b, i);
                match b.get(*i) {
                    Some(b',') => *i += 1,
                    Some(b']') => {
                        *i += 1;
                        return true;
                    }
                    _ => return false,
                }
            }
        }
        b't' => {
            if b[*i..].starts_with(b"true") {
                *i += 4;
                true
            } else {
                false
            }
        }
        b'f' => {
            if b[*i..].starts_with(b"false") {
                *i += 5;
                true
            } else {
                false
            }
        }
        b'n' => {
            if b[*i..].starts_with(b"null") {
                *i += 4;
                true
            } else {
                false
            }
        }
        b'-' | b'0'..=b'9' => {
            let start = *i;
            if b[*i] == b'-' {
                *i += 1;
            }
            let digits_start = *i;
            while *i < b.len() && b[*i].is_ascii_digit() {
                *i += 1;
            }
            if *i == digits_start {
                return false;
            }
            if b.get(*i) == Some(&b'.') {
                *i += 1;
                let frac_start = *i;
                while *i < b.len() && b[*i].is_ascii_digit() {
                    *i += 1;
                }
                if *i == frac_start {
                    return false;
                }
            }
            if matches!(b.get(*i), Some(b'e' | b'E')) {
                *i += 1;
                if matches!(b.get(*i), Some(b'+' | b'-')) {
                    *i += 1;
                }
                let exp_start = *i;
                while *i < b.len() && b[*i].is_ascii_digit() {
                    *i += 1;
                }
                if *i == exp_start {
                    return false;
                }
            }
            *i > start
        }
        _ => false,
    }
}

fn json_is_valid(raw: &str) -> bool {
    let b = raw.as_bytes();
    let mut i = 0;
    if !json_skip_value(b, &mut i, 0) {
        return false;
    }
    json_skip_ws(b, &mut i);
    i == b.len()
}

fn json_find_key_span(raw: &str, key: &str) -> Option<(usize, usize)> {
    if !json_is_valid(raw) {
        return None;
    }
    let b = raw.as_bytes();
    let mut i = 0;
    json_skip_ws(b, &mut i);
    if b.get(i) != Some(&b'{') {
        return None;
    }
    i += 1;
    loop {
        json_skip_ws(b, &mut i);
        if b.get(i) == Some(&b'}') {
            return None;
        }
        let k = json_parse_string(b, &mut i)?;
        json_skip_ws(b, &mut i);
        if b.get(i) != Some(&b':') {
            return None;
        }
        i += 1;
        json_skip_ws(b, &mut i);
        let val_start = i;
        if !json_skip_value(b, &mut i, 1) {
            return None;
        }
        let val_end = i;
        if k == key {
            return Some((val_start, val_end));
        }
        json_skip_ws(b, &mut i);
        match b.get(i) {
            Some(b',') => i += 1,
            _ => return None,
        }
    }
}

fn json_extract_i64(raw: &str, key: &str) -> Option<i64> {
    let (s, e) = json_find_key_span(raw, key)?;
    raw[s..e].trim().parse::<i64>().ok()
}

fn json_extract_str(raw: &str, key: &str) -> Option<String> {
    let (s, _e) = json_find_key_span(raw, key)?;
    let mut i = s;
    json_parse_string(raw.as_bytes(), &mut i)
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
