//! Pure runtime primitives shared by the AST evaluator and bytecode dispatcher.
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

pub(super) fn apply<'a>(
    op: Builtin,
    args: &[V<'a>],
    fuel: &mut Fuel,
    span: &Span,
) -> Result<V<'a>, Error> {
    apply_on(op, args, fuel, span, None)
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
        (Chars, [V::Str(s)]) => {
            fuel.tick(s.len(), span)?;
            V::Int(s.chars().count() as i64)
        }
        (Rows, [V::Tensor { rows, .. }]) => V::Int(*rows as i64),
        (Cols, [V::Tensor { cols, .. }]) => V::Int(*cols as i64),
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
        let err = apply(
            Builtin::AdFill,
            &[template, V::Float(1.0)],
            &mut Fuel(1),
            &span,
        )
        .unwrap_err();
        assert_eq!((err.code, err.span), ("E_LIMIT", span));
    }
}
