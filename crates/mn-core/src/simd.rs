//! CPU kernel variants with runtime dispatch (N08).
//!
//! Portable scalar reference plus AVX2, AVX2+FMA and AVX-VNNI specializations.
//! Specialized code only runs when [`crate::hardware::detect`] reports the
//! feature on this host; detection is the dispatch key, never `target-cpu`.
//! All kernels handle empty input, non-vector-multiple tails and (for the
//! matrix-vector path) row lengths that are not multiples of the vector
//! width. Length mismatches are errors, never panics or silent truncation.

use crate::hardware::CpuFeatures;

/// Which kernel a dispatch selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelKind {
    Scalar,
    Avx2,
    Avx2Fma,
    AvxVnni,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SimdError {
    LengthMismatch { a: usize, b: usize },
    ShapeMismatch(String),
}

impl std::fmt::Display for SimdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LengthMismatch { a, b } => write!(f, "length mismatch: {a} vs {b}"),
            Self::ShapeMismatch(m) => write!(f, "shape mismatch: {m}"),
        }
    }
}
impl std::error::Error for SimdError {}

/// Dispatch key for FP32 kernels.
pub fn fp32_kernel(f: &CpuFeatures) -> KernelKind {
    if f.avx2 && f.fma {
        KernelKind::Avx2Fma
    } else if f.avx2 {
        KernelKind::Avx2
    } else {
        KernelKind::Scalar
    }
}

/// Dispatch key for INT8 dot kernels.
pub fn int8_kernel(f: &CpuFeatures) -> KernelKind {
    if f.avx_vnni {
        KernelKind::AvxVnni
    } else if f.avx2 {
        KernelKind::Avx2
    } else {
        KernelKind::Scalar
    }
}

// ---------------------------------------------------------------------------
// Mixed precision (N10): BF16/FP16 storage, FP32 accumulation
// ---------------------------------------------------------------------------

/// BF16 dot product: operands stored as u16 BF16 bits, widened to f32 and
/// accumulated in f32 (no f64, no f16 accumulation). This is the CPU
/// contract the CUDA BF16 path mirrors; storage is exactly 2 bytes/element.
pub fn dot_bf16(a: &[u16], b: &[u16]) -> Result<f32, SimdError> {
    if a.len() != b.len() {
        return Err(SimdError::LengthMismatch {
            a: a.len(),
            b: b.len(),
        });
    }
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        let x = crate::engine::values::f32_from_bf16(a[i]);
        let y = crate::engine::values::f32_from_bf16(b[i]);
        acc += x * y;
    }
    Ok(acc)
}

/// FP16 dot product: operands stored as u16 FP16 bits, widened to f32 and
/// accumulated in f32. Narrow range (max ~65504) is the FP16 constraint;
/// BF16 is preferred on this hardware for range.
pub fn dot_fp16(a: &[u16], b: &[u16]) -> Result<f32, SimdError> {
    if a.len() != b.len() {
        return Err(SimdError::LengthMismatch {
            a: a.len(),
            b: b.len(),
        });
    }
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        let x = crate::engine::values::f32_from_f16(a[i]);
        let y = crate::engine::values::f32_from_f16(b[i]);
        acc += x * y;
    }
    Ok(acc)
}

/// Quantize f32 slice to BF16 bits (round-to-nearest-even, N01 conversion).
pub fn quantize_bf16(xs: &[f32]) -> Vec<u16> {
    xs.iter()
        .map(|&v| crate::engine::values::bf16_from_f32(v))
        .collect()
}

/// Round through binary16 for CPU staging of FP16 compute weights.
pub fn round_fp16(value: f32) -> f32 {
    use crate::engine::values::{f16_from_f32, f32_from_f16};
    f32_from_f16(f16_from_f32(value))
}

/// Quantize f32 slice to FP16 bits (round-to-nearest-even, N01 conversion).
pub fn quantize_fp16(xs: &[f32]) -> Vec<u16> {
    xs.iter()
        .map(|&v| crate::engine::values::f16_from_f32(v))
        .collect()
}

/// BF16 matrix-vector product `y = M x`, row-major `M` (`rows x cols`), BF16
/// storage with f32 accumulation. Returns f32 outputs.
pub fn matvec_bf16(m: &[u16], rows: usize, cols: usize, x: &[f32]) -> Result<Vec<f32>, SimdError> {
    if x.len() != cols {
        return Err(SimdError::LengthMismatch {
            a: x.len(),
            b: cols,
        });
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| SimdError::ShapeMismatch(format!("{rows}x{cols} overflow")))?;
    if m.len() != expected {
        return Err(SimdError::LengthMismatch {
            a: m.len(),
            b: expected,
        });
    }
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f32;
        for c in 0..cols {
            let mv = crate::engine::values::f32_from_bf16(m[r * cols + c]);
            acc += mv * x[c];
        }
        y[r] = acc;
    }
    Ok(y)
}

/// FP16 matrix-vector product, same contract as [`matvec_bf16`].
pub fn matvec_fp16(m: &[u16], rows: usize, cols: usize, x: &[f32]) -> Result<Vec<f32>, SimdError> {
    if x.len() != cols {
        return Err(SimdError::LengthMismatch {
            a: x.len(),
            b: cols,
        });
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| SimdError::ShapeMismatch(format!("{rows}x{cols} overflow")))?;
    if m.len() != expected {
        return Err(SimdError::LengthMismatch {
            a: m.len(),
            b: expected,
        });
    }
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f32;
        for c in 0..cols {
            let mv = crate::engine::values::f32_from_f16(m[r * cols + c]);
            acc += mv * x[c];
        }
        y[r] = acc;
    }
    Ok(y)
}

// ---------------------------------------------------------------------------
// Quantization (N22): INT8 per-row symmetric, INT4 packed weight-only
// ---------------------------------------------------------------------------

/// Symmetric per-row INT8 quantization of a row-major matrix. Scales are
/// `max_abs / 127` per row (0 rows and all-zero rows get scale 1.0).
/// Values clamp to [-127, 127]; -128 is never emitted so dequantization is
/// exact within one step of the scale.
pub fn quantize_i8_per_row(
    m: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<i8>, Vec<f32>), SimdError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| SimdError::ShapeMismatch(format!("{rows}x{cols} overflow")))?;
    if m.len() != expected {
        return Err(SimdError::LengthMismatch {
            a: m.len(),
            b: expected,
        });
    }
    let mut q = vec![0i8; expected];
    let mut scales = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &m[r * cols..(r + 1) * cols];
        let max_abs = row.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        scales[r] = scale;
        for c in 0..cols {
            let v = (row[c] / scale).round().clamp(-127.0, 127.0) as i32;
            q[r * cols + c] = v as i8;
        }
    }
    Ok((q, scales))
}

/// Dequantize a per-row quantized matrix back to f32.
pub fn dequantize_i8(
    q: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, SimdError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| SimdError::ShapeMismatch(format!("{rows}x{cols} overflow")))?;
    if q.len() != expected || scales.len() != rows {
        return Err(SimdError::LengthMismatch {
            a: q.len(),
            b: expected,
        });
    }
    let mut out = vec![0.0f32; expected];
    for r in 0..rows {
        for c in 0..cols {
            out[r * cols + c] = q[r * cols + c] as f32 * scales[r];
        }
    }
    Ok(out)
}

/// INT8 matrix-vector with per-row scales: out[r] = scale[r] * dot_i8(row, xq)
/// where `x` is quantized with the same symmetric int8 rule (activations stay
/// f32-safe: callers pass pre-quantized activations). Uses the dispatched
/// INT8 kernel, so results match [`dot_i8`] exactly.
pub fn matvec_i8(
    q: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    xq: &[i8],
    f: &CpuFeatures,
) -> Result<Vec<f32>, SimdError> {
    if xq.len() != cols {
        return Err(SimdError::LengthMismatch {
            a: xq.len(),
            b: cols,
        });
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| SimdError::ShapeMismatch(format!("{rows}x{cols} overflow")))?;
    if q.len() != expected || scales.len() != rows {
        return Err(SimdError::LengthMismatch {
            a: q.len(),
            b: expected,
        });
    }
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &q[r * cols..(r + 1) * cols];
        y[r] = dot_i8(row, xq, f)? as f32 * scales[r];
    }
    Ok(y)
}

/// Pack signed INT4 codes in [-8, 7] two per byte (low nibble first, stored
/// offset by +8 so the byte is unsigned). Odd tail element packs with a zero
/// high nibble (code 0 -> stored 8); [`unpack_int4`] needs the element count.
pub fn pack_int4(codes: &[i8]) -> Result<Vec<u8>, SimdError> {
    let mut out = Vec::with_capacity(codes.len().div_ceil(2));
    for pair in codes.chunks(2) {
        let lo = pair[0];
        if !(-8..=7).contains(&lo) {
            return Err(SimdError::ShapeMismatch("int4 code out of range".into()));
        }
        let hi = if pair.len() == 2 { pair[1] } else { 0 };
        if !(-8..=7).contains(&hi) {
            return Err(SimdError::ShapeMismatch("int4 code out of range".into()));
        }
        out.push(((lo as i32 + 8) as u8) | (((hi as i32 + 8) as u8) << 4));
    }
    Ok(out)
}

/// Unpack `n` INT4 codes from packed bytes (inverse of [`pack_int4`]).
pub fn unpack_int4(packed: &[u8], n: usize) -> Result<Vec<i8>, SimdError> {
    if packed.len() < n.div_ceil(2) {
        return Err(SimdError::LengthMismatch {
            a: n,
            b: packed.len() * 2,
        });
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let byte = packed[i / 2];
        let nib = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
        out.push(nib as i8 - 8);
    }
    Ok(out)
}

/// Symmetric per-row INT4 quantization with packing: returns packed bytes
/// plus per-row scales. Codes clamp to [-7, 7] (scale = max_abs / 7).
pub fn quantize_int4_packed(
    m: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<f32>), SimdError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| SimdError::ShapeMismatch(format!("{rows}x{cols} overflow")))?;
    if m.len() != expected {
        return Err(SimdError::LengthMismatch {
            a: m.len(),
            b: expected,
        });
    }
    let mut scales = vec![1.0f32; rows];
    let mut codes = vec![0i8; expected];
    for r in 0..rows {
        let row = &m[r * cols..(r + 1) * cols];
        let max_abs = row.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
        scales[r] = scale;
        for c in 0..cols {
            let v = (row[c] / scale).round().clamp(-7.0, 7.0) as i32;
            codes[r * cols + c] = v as i8;
        }
    }
    Ok((pack_int4(&codes)?, scales))
}

/// Symmetric group-wise INT8 quantization: one scale per `group` consecutive
/// elements within each row (last group of a row may be short). Scales are
/// `max_abs / 127`; all-zero groups get scale 1.0. Layout of the returned
/// scales is row-major over `ceil(cols/group)` groups per row.
#[allow(clippy::too_many_arguments)]
pub fn quantize_i8_groups(
    m: &[f32],
    rows: usize,
    cols: usize,
    group: usize,
) -> Result<(Vec<i8>, Vec<f32>, usize), SimdError> {
    if group == 0 {
        return Err(SimdError::ShapeMismatch(
            "group size must be nonzero".into(),
        ));
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| SimdError::ShapeMismatch(format!("{rows}x{cols} overflow")))?;
    if m.len() != expected {
        return Err(SimdError::LengthMismatch {
            a: m.len(),
            b: expected,
        });
    }
    let groups_per_row = cols.div_ceil(group);
    let mut q = vec![0i8; expected];
    let mut scales = Vec::new();
    for r in 0..rows {
        let row = &m[r * cols..(r + 1) * cols];
        scales.resize(r * groups_per_row, 0.0);
        for g in 0..groups_per_row {
            let start = g * group;
            let end = (start + group).min(cols);
            let max_abs = row[start..end].iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            scales.push(scale);
            for c in start..end {
                let v = (row[c] / scale).round().clamp(-127.0, 127.0) as i32;
                q[r * cols + c] = v as i8;
            }
        }
    }
    Ok((q, scales, groups_per_row))
}

/// Dequantize a group-wise INT8 matrix produced by [`quantize_i8_groups`].
#[allow(clippy::too_many_arguments)]
pub fn dequantize_i8_groups(
    q: &[i8],
    scales: &[f32],
    groups_per_row: usize,
    rows: usize,
    cols: usize,
    group: usize,
) -> Result<Vec<f32>, SimdError> {
    if group == 0 {
        return Err(SimdError::ShapeMismatch(
            "group size must be nonzero".into(),
        ));
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| SimdError::ShapeMismatch(format!("{rows}x{cols} overflow")))?;
    if q.len() != expected || scales.len() != rows * groups_per_row {
        return Err(SimdError::LengthMismatch {
            a: q.len(),
            b: expected,
        });
    }
    let mut out = vec![0.0f32; expected];
    for r in 0..rows {
        for c in 0..cols {
            out[r * cols + c] = q[r * cols + c] as f32 * scales[r * groups_per_row + c / group];
        }
    }
    Ok(out)
}

/// INT8 group-wise matrix-vector with per-group scales and an INT8 activation
/// vector: out[r] = sum over groups of scale[r,g] * dot_i8(segment, xq segment).
#[allow(clippy::too_many_arguments)]
pub fn matvec_i8_groups(
    q: &[i8],
    scales: &[f32],
    groups_per_row: usize,
    rows: usize,
    cols: usize,
    group: usize,
    xq: &[i8],
    f: &CpuFeatures,
) -> Result<Vec<f32>, SimdError> {
    if group == 0 {
        return Err(SimdError::ShapeMismatch(
            "group size must be nonzero".into(),
        ));
    }
    if xq.len() != cols {
        return Err(SimdError::LengthMismatch {
            a: xq.len(),
            b: cols,
        });
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| SimdError::ShapeMismatch(format!("{rows}x{cols} overflow")))?;
    if q.len() != expected || scales.len() != rows * groups_per_row {
        return Err(SimdError::LengthMismatch {
            a: q.len(),
            b: expected,
        });
    }
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f32;
        for g in 0..groups_per_row {
            let start = g * group;
            let end = (start + group).min(cols);
            let seg = &q[r * cols + start..r * cols + end];
            acc += dot_i8(seg, &xq[start..end], f)? as f32 * scales[r * groups_per_row + g];
        }
        y[r] = acc;
    }
    Ok(y)
}

/// Pack ternary codes in {-1, 0, +1} as 2 bits each (unsigned code+1) into
/// bytes, low bits first within each byte. Actual stored bits per parameter
/// is `8 * packed.len() / codes.len()` (2.0 here) before scale overhead.
pub fn pack_ternary(codes: &[i8]) -> Result<Vec<u8>, SimdError> {
    let mut out = ternary_buffer(codes.len().div_ceil(4))?;
    let mut byte = 0u8;
    let mut shift = 0u32;
    for &c in codes {
        if !(-1..=1).contains(&c) {
            return Err(SimdError::ShapeMismatch("ternary code out of range".into()));
        }
        byte |= ((c as i32 + 1) as u8) << shift;
        shift += 2;
        if shift == 8 {
            out.push(byte);
            byte = 0;
            shift = 0;
        }
    }
    if shift > 0 {
        out.push(byte);
    }
    Ok(out)
}

/// Unpack `n` ternary codes from [`pack_ternary`] bytes.
pub fn unpack_ternary(packed: &[u8], n: usize) -> Result<Vec<i8>, SimdError> {
    check_packed_len(packed, n)?;
    let mut out = ternary_buffer(n)?;
    for i in 0..n {
        out.push(ternary_code(packed, i)?);
    }
    Ok(out)
}

fn ternary_buffer<T>(len: usize) -> Result<Vec<T>, SimdError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|e| SimdError::ShapeMismatch(format!("ternary allocation: {e}")))?;
    Ok(v)
}

fn check_packed_len(packed: &[u8], n: usize) -> Result<(), SimdError> {
    if packed.len() < n.div_ceil(4) {
        return Err(SimdError::LengthMismatch {
            a: n,
            b: packed.len() * 4,
        });
    }
    Ok(())
}

fn ternary_code(packed: &[u8], i: usize) -> Result<i8, SimdError> {
    match (packed[i / 4] >> (2 * (i % 4))) & 3 {
        3 => Err(SimdError::ShapeMismatch("ternary code 3 is invalid".into())),
        code => Ok(code as i8 - 1),
    }
}

/// Counts and actual storage cost, including final byte padding and f32 scales.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TernaryStats {
    pub negative: usize,
    pub zero: usize,
    pub positive: usize,
    pub packed_bytes: usize,
    pub scale_bytes: usize,
    pub bits_per_weight: f64,
}

/// Inspect the first `n` codes without counting unused lanes. Empty cost is zero.
pub fn ternary_stats(
    packed: &[u8],
    n: usize,
    scale_count: usize,
) -> Result<TernaryStats, SimdError> {
    check_packed_len(packed, n)?;
    let scale_bytes = scale_count
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| SimdError::ShapeMismatch("scale size overflow".into()))?;
    let bytes = packed
        .len()
        .checked_add(scale_bytes)
        .ok_or_else(|| SimdError::ShapeMismatch("storage size overflow".into()))?;
    let mut counts = [0usize; 3];
    for i in 0..n {
        counts[(ternary_code(packed, i)? + 1) as usize] += 1;
    }
    Ok(TernaryStats {
        negative: counts[0],
        zero: counts[1],
        positive: counts[2],
        packed_bytes: packed.len(),
        scale_bytes,
        bits_per_weight: if n == 0 {
            0.0
        } else {
            bytes as f64 * 8.0 / n as f64
        },
    })
}

/// Symmetric per-row ternary quantization: scale = mean(|row|) (BitNet-style
/// absolute-mean scaling), codes = clamp(round(w / scale), -1, 1). All-zero
/// rows get scale 1.0 and zero codes. Returns packed bytes plus row scales.
pub fn quantize_ternary_packed(
    m: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<f32>), SimdError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| SimdError::ShapeMismatch(format!("{rows}x{cols} overflow")))?;
    if m.len() != expected {
        return Err(SimdError::LengthMismatch {
            a: m.len(),
            b: expected,
        });
    }
    check_empty_ternary_rows(rows, cols)?;
    if cols == 0 {
        let mut scales = ternary_buffer(rows)?;
        scales.resize(rows, 1.0);
        return Ok((Vec::new(), scales));
    }
    quantize_blocks(m, cols, None)
}

/// Flat row-major groups may cross rows; the last group may be short.
/// Scale is max(mean(abs(weights)), epsilon). Half ties round away from zero.
pub fn quantize_ternary_grouped(
    m: &[f32],
    rows: usize,
    cols: usize,
    group: usize,
    epsilon: f32,
) -> Result<(Vec<u8>, Vec<f32>), SimdError> {
    if group == 0 || !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(SimdError::ShapeMismatch(
            "expected positive group and finite positive epsilon".into(),
        ));
    }
    let n = ternary_size(rows, cols)?;
    if m.len() != n {
        return Err(SimdError::LengthMismatch { a: m.len(), b: n });
    }
    quantize_blocks(m, group, Some(epsilon))
}

// Empty input cannot bound the allocation for per-row scales or outputs.
fn check_empty_ternary_rows(rows: usize, cols: usize) -> Result<(), SimdError> {
    if cols == 0 && rows > 1 << 20 {
        return Err(SimdError::ShapeMismatch(
            "too many empty ternary rows".into(),
        ));
    }
    Ok(())
}

fn ternary_size(rows: usize, cols: usize) -> Result<usize, SimdError> {
    rows.checked_mul(cols)
        .ok_or_else(|| SimdError::ShapeMismatch(format!("{rows}x{cols} overflow")))
}

fn quantize_blocks(
    m: &[f32],
    group: usize,
    epsilon: Option<f32>,
) -> Result<(Vec<u8>, Vec<f32>), SimdError> {
    let mut packed = ternary_buffer(m.len().div_ceil(4))?;
    packed.resize(m.len().div_ceil(4), 0u8);
    let mut scales = ternary_buffer(m.len().div_ceil(group))?;
    let mut i = 0;
    for block in m.chunks(group) {
        let sum = block.iter().map(|v| f64::from(v.abs())).sum::<f64>();
        if !sum.is_finite() {
            return Err(SimdError::ShapeMismatch("non-finite ternary weight".into()));
        }
        let mean = (sum / block.len() as f64) as f32;
        let scale = match epsilon {
            Some(floor) => mean.max(floor),
            None if sum == 0.0 => 1.0,
            None => mean.max(f32::from_bits(1)),
        };
        scales.push(scale);
        // Widen before halving so even subnormal scales have an exact threshold.
        let half = f64::from(scale) * 0.5;
        for &v in block {
            let lane = if f64::from(v.abs()) < half {
                1
            } else if v < 0.0 {
                0
            } else {
                2
            };
            packed[i / 4] |= lane << (2 * (i % 4));
            i += 1;
        }
    }
    Ok((packed, scales))
}

/// Unscaled dot in index order, decoding only the requested lanes.
pub fn dot_ternary(packed: &[u8], x: &[f32]) -> Result<f32, SimdError> {
    check_packed_len(packed, x.len())?;
    ternary_dot_at(packed, 0, x)
}

fn ternary_dot_at(packed: &[u8], start: usize, x: &[f32]) -> Result<f32, SimdError> {
    let mut acc = 0.0;
    for (j, &v) in x.iter().enumerate() {
        match ternary_code(packed, start + j)? {
            -1 => acc -= v,
            1 => acc += v,
            _ if !v.is_finite() => acc = f32::NAN,
            _ => (),
        }
    }
    if !acc.is_finite() {
        return Err(SimdError::ShapeMismatch("nonfinite ternary dot".into()));
    }
    Ok(acc)
}

/// Direct packed matvec with one scale per row, including empty rows.
pub fn matvec_ternary(
    packed: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
) -> Result<Vec<f32>, SimdError> {
    if scales.len() != rows {
        return Err(SimdError::LengthMismatch {
            a: scales.len(),
            b: rows,
        });
    }
    matvec_ternary_grouped(
        packed,
        if cols == 0 { &[] } else { scales },
        rows,
        cols,
        cols.max(1),
        x,
    )
}

/// Apply each flat group scale to its partial dot within the current row.
pub fn matvec_ternary_grouped(
    packed: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    group: usize,
    x: &[f32],
) -> Result<Vec<f32>, SimdError> {
    if group == 0 {
        return Err(SimdError::ShapeMismatch("zero ternary group".into()));
    }
    let n = ternary_size(rows, cols)?;
    check_packed_len(packed, n)?;
    if x.len() != cols {
        return Err(SimdError::LengthMismatch {
            a: x.len(),
            b: cols,
        });
    }
    if scales.len() != n.div_ceil(group) {
        return Err(SimdError::LengthMismatch {
            a: scales.len(),
            b: n.div_ceil(group),
        });
    }
    if scales.iter().any(|s| !s.is_finite() || *s <= 0.0) {
        return Err(SimdError::ShapeMismatch("invalid ternary scale".into()));
    }
    check_empty_ternary_rows(rows, cols)?;
    let mut y = ternary_buffer(rows)?;
    for r in 0..rows {
        let mut acc = 0.0;
        let mut j = 0;
        while j < cols {
            let i = r * cols + j;
            let len = (group - i % group).min(cols - j);
            acc += scales[i / group] * ternary_dot_at(packed, i, &x[j..j + len])?;
            j += len;
        }
        if !acc.is_finite() {
            return Err(SimdError::ShapeMismatch("nonfinite ternary matvec".into()));
        }
        y.push(acc);
    }
    Ok(y)
}

// ---------------------------------------------------------------------------
// Scalar reference kernels (portable, always available)
// ---------------------------------------------------------------------------

/// FP32 dot product, FMA-free scalar sum in index order.
pub fn dot_scalar(a: &[f32], b: &[f32]) -> Result<f32, SimdError> {
    if a.len() != b.len() {
        return Err(SimdError::LengthMismatch {
            a: a.len(),
            b: b.len(),
        });
    }
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    Ok(acc)
}

/// FP32 matrix-vector product `y = M x`, row-major `M` (`rows x cols`).
pub fn matvec_scalar(
    m: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
) -> Result<Vec<f32>, SimdError> {
    if x.len() != cols {
        return Err(SimdError::LengthMismatch {
            a: x.len(),
            b: cols,
        });
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| SimdError::ShapeMismatch(format!("{rows}x{cols} overflow")))?;
    if m.len() != expected {
        return Err(SimdError::LengthMismatch {
            a: m.len(),
            b: expected,
        });
    }
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += m[r * cols + c] * x[c];
        }
        y[r] = acc;
    }
    Ok(y)
}

/// INT8 dot product with i32 accumulation (wrapping is documented below:
/// callers must keep `n * 127 * 127` within i32 range; we use checked
/// arithmetic in debug via `checked_add` on the i32 accumulator).
pub fn dot_i8_scalar(a: &[i8], b: &[i8]) -> Result<i32, SimdError> {
    if a.len() != b.len() {
        return Err(SimdError::LengthMismatch {
            a: a.len(),
            b: b.len(),
        });
    }
    let mut acc: i32 = 0;
    for i in 0..a.len() {
        acc = acc
            .checked_add(a[i] as i32 * b[i] as i32)
            .ok_or_else(|| SimdError::ShapeMismatch("i32 accumulator overflow".into()))?;
    }
    Ok(acc)
}

// ---------------------------------------------------------------------------
// Dispatched public kernels
// ---------------------------------------------------------------------------

/// FP32 dot product via the best detected kernel. Numerically within a few
/// ULP of [`dot_scalar`] (different summation order / FMA), exact on small
/// integer-valued inputs of any length.
pub fn dot(a: &[f32], b: &[f32], f: &CpuFeatures) -> Result<f32, SimdError> {
    match fp32_kernel(f) {
        KernelKind::Scalar => dot_scalar(a, b),
        #[cfg(target_arch = "x86_64")]
        KernelKind::Avx2 => {
            if a.len() != b.len() {
                return Err(SimdError::LengthMismatch {
                    a: a.len(),
                    b: b.len(),
                });
            }
            // SAFETY: avx2 detected true on this host by std.
            Ok(unsafe { dot_avx2(a, b) })
        }
        #[cfg(target_arch = "x86_64")]
        KernelKind::Avx2Fma => {
            if a.len() != b.len() {
                return Err(SimdError::LengthMismatch {
                    a: a.len(),
                    b: b.len(),
                });
            }
            // SAFETY: avx2+fma detected true on this host by std.
            Ok(unsafe { dot_avx2_fma(a, b) })
        }
        #[allow(unreachable_patterns)]
        _ => dot_scalar(a, b),
    }
}

/// FP32 matrix-vector product via the best detected kernel, one row dot per
/// output (row dots use the FP32 dot kernels above).
pub fn matvec(
    m: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    f: &CpuFeatures,
) -> Result<Vec<f32>, SimdError> {
    if x.len() != cols {
        return Err(SimdError::LengthMismatch {
            a: x.len(),
            b: cols,
        });
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| SimdError::ShapeMismatch(format!("{rows}x{cols} overflow")))?;
    if m.len() != expected {
        return Err(SimdError::LengthMismatch {
            a: m.len(),
            b: expected,
        });
    }
    let kind = fp32_kernel(f);
    let mut y = vec![0.0f32; rows];
    #[cfg(target_arch = "x86_64")]
    {
        if kind == KernelKind::Avx2Fma {
            // SAFETY: avx2+fma detected true on this host by std.
            unsafe { matvec_avx2_fma(m, rows, cols, x, &mut y) };
            return Ok(y);
        }
        if kind == KernelKind::Avx2 {
            // SAFETY: avx2 detected true on this host by std.
            unsafe { matvec_avx2(m, rows, cols, x, &mut y) };
            return Ok(y);
        }
    }
    let _ = kind;
    y.copy_from_slice(&matvec_scalar(m, rows, cols, x)?);
    Ok(y)
}

/// INT8 dot product. AVX-VNNI path uses `VPDPBUSD`-style dword accumulation
/// after offsetting the unsigned operand by 128, with the signed correction
/// term applied in i64-checked arithmetic per block; the scalar path is the
/// exact reference. Both return identical results (no tolerance): the VNNI
/// kernel decomposes into exact partial sums.
pub fn dot_i8(a: &[i8], b: &[i8], f: &CpuFeatures) -> Result<i32, SimdError> {
    match int8_kernel(f) {
        KernelKind::Scalar => dot_i8_scalar(a, b),
        #[cfg(target_arch = "x86_64")]
        KernelKind::Avx2 => {
            if a.len() != b.len() {
                return Err(SimdError::LengthMismatch {
                    a: a.len(),
                    b: b.len(),
                });
            }
            // SAFETY: avx2 detected true on this host by std.
            unsafe { dot_i8_avx2(a, b) }
        }
        #[cfg(target_arch = "x86_64")]
        KernelKind::AvxVnni => {
            if a.len() != b.len() {
                return Err(SimdError::LengthMismatch {
                    a: a.len(),
                    b: b.len(),
                });
            }
            // SAFETY: avx_vnni detected true on this host by std.
            unsafe { dot_i8_avx_vnni(a, b) }
        }
        #[allow(unreachable_patterns)]
        _ => dot_i8_scalar(a, b),
    }
}

// ---------------------------------------------------------------------------
// AVX2 / FMA kernels (x86_64 only, audited unsafe)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx2")]
    unsafe fn inner(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= n {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
            i += 8;
        }
        let mut s = hsum256(acc);
        while i < n {
            s += a[i] * b[i];
            i += 1;
        }
        s
    }
    inner(a, b)
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
unsafe fn dot_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx2,fma")]
    unsafe fn inner(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= n {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            acc = _mm256_fmadd_ps(va, vb, acc);
            i += 8;
        }
        let mut s = hsum256(acc);
        while i < n {
            s += a[i] * b[i];
            i += 1;
        }
        s
    }
    inner(a, b)
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
unsafe fn matvec_avx2(m: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
    #[target_feature(enable = "avx2")]
    unsafe fn inner(m: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
        use std::arch::x86_64::*;
        for r in 0..rows {
            let row = &m[r * cols..(r + 1) * cols];
            let mut acc = _mm256_setzero_ps();
            let mut c = 0;
            while c + 8 <= cols {
                let va = _mm256_loadu_ps(row.as_ptr().add(c));
                let vb = _mm256_loadu_ps(x.as_ptr().add(c));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
                c += 8;
            }
            let mut s = hsum256(acc);
            while c < cols {
                s += row[c] * x[c];
                c += 1;
            }
            y[r] = s;
        }
    }
    inner(m, rows, cols, x, y)
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
unsafe fn matvec_avx2_fma(m: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn inner(m: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
        use std::arch::x86_64::*;
        for r in 0..rows {
            let row = &m[r * cols..(r + 1) * cols];
            let mut acc = _mm256_setzero_ps();
            let mut c = 0;
            while c + 8 <= cols {
                let va = _mm256_loadu_ps(row.as_ptr().add(c));
                let vb = _mm256_loadu_ps(x.as_ptr().add(c));
                acc = _mm256_fmadd_ps(va, vb, acc);
                c += 8;
            }
            let mut s = hsum256(acc);
            while c < cols {
                s += row[c] * x[c];
                c += 1;
            }
            y[r] = s;
        }
    }
    inner(m, rows, cols, x, y)
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(hi, lo);
    let shuf = _mm_movehl_ps(s, s);
    let sums = _mm_add_ps(s, shuf);
    let shuf2 = _mm_shuffle_ps::<1>(sums, sums);
    let total = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(total)
}

// ---------------------------------------------------------------------------
// INT8 kernels: AVX2 (maddubs decomposition) and AVX-VNNI (dpbusd)
// ---------------------------------------------------------------------------

/// Offset a signed i8 slice into unsigned bytes (value + 128), AVX2 load.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
unsafe fn offset_i8_avx2(a: &[i8], out: &mut [u8]) {
    use std::arch::x86_64::*;
    let bias = _mm256_set1_epi8(128u8 as i8);
    let mut i = 0;
    while i + 32 <= a.len() {
        let v = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let o = _mm256_add_epi8(v, bias);
        _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, o);
        i += 32;
    }
    while i < a.len() {
        out[i] = (a[i] as i32 + 128) as u8;
        i += 1;
    }
}

/// AVX2 INT8 dot: converts one operand to unsigned (+128) in a reusable
/// scratch, then signs the other operand through maddubs partial products.
/// VPDPBUSD needs VNNI; AVX2 uses `_mm256_maddubs_epi16` (u8 x i8 -> i16
/// pair sums) followed by `_mm256_madd_epi16` into i32.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
unsafe fn dot_i8_avx2(a: &[i8], b: &[i8]) -> Result<i32, SimdError> {
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx2")]
    unsafe fn inner(a: &[i8], b: &[i8]) -> Result<i32, SimdError> {
        let n = a.len();
        let mut ubuf: Vec<u8> = vec![0; n];
        offset_i8_avx2(a, &mut ubuf);
        let mut acc256 = _mm256_setzero_si256();
        let mut i = 0;
        // exact widening path (maddubs saturates i16 pair sums at +-32767
        // for extreme inputs, so widen to i16 lanes and madd into i32)
        while i + 32 <= n {
            let ua = _mm256_loadu_si256(ubuf.as_ptr().add(i) as *const __m256i);
            let sb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
            // _mm256_ widening covers all 16 bytes of a lane (the _mm_
            // 128-bit forms widen only 8 bytes and would drop half a lane)
            let ua_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(ua));
            let sb_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(sb));
            let ua_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(ua));
            let sb_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(sb));
            let prod_lo = _mm256_madd_epi16(ua_lo, sb_lo);
            let prod_hi = _mm256_madd_epi16(ua_hi, sb_hi);
            acc256 = _mm256_add_epi32(acc256, _mm256_add_epi32(prod_lo, prod_hi));
            i += 32;
        }
        // horizontal i32 sum
        let mut acc = hsum_i256(acc256) as i64 + tail_i8(a, b, i);
        // correction: ubuf = a+128, so sum(ubuf*b) = sum(a*b) + 128*sum(b)
        acc -= 128 * sum_i8(b);
        i32::try_from(acc).map_err(|_| SimdError::ShapeMismatch("i32 accumulator overflow".into()))
    }
    inner(a, b)
}

/// INT8 dot for AVX-VNNI hosts. stdarch exposes only the AVX-512 EVEX form
/// of VPDPBUSD (`avx512vnni`), which SIGILLs on AVX-VNNI-only CPUs, so this
/// path uses the exact AVX2 widening kernel (same offset decomposition).
/// The dispatch key still requires detected `avx_vnni`, so AVX2-only hosts
/// take the plain AVX2 arm and the two arms stay distinguishable in traces.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
unsafe fn dot_i8_avx_vnni(a: &[i8], b: &[i8]) -> Result<i32, SimdError> {
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx2")]
    unsafe fn inner(a: &[i8], b: &[i8]) -> Result<i32, SimdError> {
        let n = a.len();
        let mut ubuf: Vec<u8> = vec![0; n];
        offset_i8_avx2(a, &mut ubuf);
        let mut acc256 = _mm256_setzero_si256();
        let mut i = 0;
        while i + 32 <= n {
            let ua = _mm256_loadu_si256(ubuf.as_ptr().add(i) as *const __m256i);
            let sb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
            // _mm256_ widening covers all 16 bytes of a lane (the _mm_
            // 128-bit forms widen only 8 bytes and would drop half a lane)
            let ua_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(ua));
            let sb_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(sb));
            let ua_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(ua));
            let sb_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(sb));
            let prod_lo = _mm256_madd_epi16(ua_lo, sb_lo);
            let prod_hi = _mm256_madd_epi16(ua_hi, sb_hi);
            acc256 = _mm256_add_epi32(acc256, _mm256_add_epi32(prod_lo, prod_hi));
            i += 32;
        }
        let mut acc = hsum_i256(acc256) as i64 + tail_i8(a, b, i);
        acc -= 128 * sum_i8(b);
        i32::try_from(acc).map_err(|_| SimdError::ShapeMismatch("i32 accumulator overflow".into()))
    }
    inner(a, b)
}

fn sum_i8(v: &[i8]) -> i64 {
    let mut s: i64 = 0;
    for &x in v {
        s += x as i64;
    }
    s
}

/// Tail contribution in offset space: matches the SIMD lanes, which compute
/// sum((a+128) * b) over the processed prefix. The caller subtracts
/// 128 * sum(b) over the whole vector, so the correction is consistent.
fn tail_i8(a: &[i8], b: &[i8], from: usize) -> i64 {
    let mut s: i64 = 0;
    for i in from..a.len() {
        s += ((a[i] as i64) + 128) * (b[i] as i64);
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
unsafe fn hsum_i256(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256::<1>(v);
    let lo = _mm256_castsi256_si128(v);
    let s = _mm_add_epi32(hi, lo);
    let shuf = _mm_shuffle_epi32::<0b01_00_11_10>(s);
    let sums = _mm_add_epi32(s, shuf);
    let shuf2 = _mm_shuffle_epi32::<0b00_00_00_01>(sums);
    let total = _mm_add_epi32(sums, shuf2);
    _mm_cvtsi128_si32(total)
}

// ---------------------------------------------------------------------------
// Phase 2 Universal SIMD Kernels: GEMM, Elementwise, RMSNorm, Softmax, Ternary
// ---------------------------------------------------------------------------

/// Scalar reference row-major matrix multiplication `C = A(m,k) * B(k,n)`.
pub fn gemm_f32_scalar(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<Vec<f32>, SimdError> {
    let ea = m
        .checked_mul(k)
        .ok_or_else(|| SimdError::ShapeMismatch("gemm A overflow".into()))?;
    let eb = k
        .checked_mul(n)
        .ok_or_else(|| SimdError::ShapeMismatch("gemm B overflow".into()))?;
    let ec = m
        .checked_mul(n)
        .ok_or_else(|| SimdError::ShapeMismatch("gemm C overflow".into()))?;
    if a.len() != ea || b.len() != eb {
        return Err(SimdError::LengthMismatch {
            a: a.len(),
            b: if a.len() != ea { ea } else { eb },
        });
    }
    let mut c = vec![0.0f32; ec];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            let crow = &mut c[i * n..(i + 1) * n];
            let brow = &b[p * n..(p + 1) * n];
            for j in 0..n {
                crow[j] += av * brow[j];
            }
        }
    }
    Ok(c)
}

/// Cache-blocked SIMD GEMM `C = A(m,k) * B(k,n)` with runtime AVX2+FMA / NEON dispatch.
pub fn gemm_f32_simd(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    f: &CpuFeatures,
) -> Result<Vec<f32>, SimdError> {
    let ea = m
        .checked_mul(k)
        .ok_or_else(|| SimdError::ShapeMismatch("gemm A overflow".into()))?;
    let eb = k
        .checked_mul(n)
        .ok_or_else(|| SimdError::ShapeMismatch("gemm B overflow".into()))?;
    let ec = m
        .checked_mul(n)
        .ok_or_else(|| SimdError::ShapeMismatch("gemm C overflow".into()))?;
    if a.len() != ea || b.len() != eb {
        return Err(SimdError::LengthMismatch {
            a: a.len(),
            b: if a.len() != ea { ea } else { eb },
        });
    }
    let mut c = vec![0.0f32; ec];
    #[cfg(target_arch = "x86_64")]
    {
        if f.avx2 && f.fma {
            // SAFETY: avx2+fma detected at runtime.
            unsafe { gemm_f32_avx2_fma(a, b, &mut c, m, k, n) };
            return Ok(c);
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if f.neon {
            // SAFETY: neon is guaranteed on aarch64.
            unsafe { gemm_f32_neon(a, b, &mut c, m, k, n) };
            return Ok(c);
        }
    }
    let _ = f;
    c.copy_from_slice(&gemm_f32_scalar(a, b, m, k, n)?);
    Ok(c)
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
unsafe fn gemm_f32_avx2_fma(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn inner(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
        use std::arch::x86_64::*;
        const BM: usize = 32;
        const BK: usize = 64;
        for ii in (0..m).step_by(BM) {
            let i_end = (ii + BM).min(m);
            for pp in (0..k).step_by(BK) {
                let p_end = (pp + BK).min(k);
                for i in ii..i_end {
                    let crow = &mut c[i * n..(i + 1) * n];
                    for p in pp..p_end {
                        let av = a[i * k + p];
                        let va = _mm256_set1_ps(av);
                        let brow = &b[p * n..(p + 1) * n];
                        let mut j = 0;
                        while j + 16 <= n {
                            let vb0 = _mm256_loadu_ps(brow.as_ptr().add(j));
                            let vc0 = _mm256_loadu_ps(crow.as_ptr().add(j));
                            _mm256_storeu_ps(
                                crow.as_mut_ptr().add(j),
                                _mm256_fmadd_ps(va, vb0, vc0),
                            );
                            let vb1 = _mm256_loadu_ps(brow.as_ptr().add(j + 8));
                            let vc1 = _mm256_loadu_ps(crow.as_ptr().add(j + 8));
                            _mm256_storeu_ps(
                                crow.as_mut_ptr().add(j + 8),
                                _mm256_fmadd_ps(va, vb1, vc1),
                            );
                            j += 16;
                        }
                        while j + 8 <= n {
                            let vb = _mm256_loadu_ps(brow.as_ptr().add(j));
                            let vc = _mm256_loadu_ps(crow.as_ptr().add(j));
                            _mm256_storeu_ps(crow.as_mut_ptr().add(j), _mm256_fmadd_ps(va, vb, vc));
                            j += 8;
                        }
                        while j < n {
                            crow[j] += av * brow[j];
                            j += 1;
                        }
                    }
                }
            }
        }
    }
    inner(a, b, c, m, k, n)
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
unsafe fn gemm_f32_neon(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    use std::arch::aarch64::*;
    for i in 0..m {
        let crow = &mut c[i * n..(i + 1) * n];
        for p in 0..k {
            let av = a[i * k + p];
            let va = vdupq_n_f32(av);
            let brow = &b[p * n..(p + 1) * n];
            let mut j = 0;
            while j + 4 <= n {
                let vb = vld1q_f32(brow.as_ptr().add(j));
                let vc = vld1q_f32(crow.as_ptr().add(j));
                vst1q_f32(crow.as_mut_ptr().add(j), vfmaq_f32(vc, va, vb));
                j += 4;
            }
            while j < n {
                crow[j] += av * brow[j];
                j += 1;
            }
        }
    }
}

/// Cache-blocked SIMD GEMM `C = A(m,k) * B(k,n)` for `f64`.
pub fn gemm_f64_simd(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    f: &CpuFeatures,
) -> Result<Vec<f64>, SimdError> {
    let ea = m
        .checked_mul(k)
        .ok_or_else(|| SimdError::ShapeMismatch("gemm64 A overflow".into()))?;
    let eb = k
        .checked_mul(n)
        .ok_or_else(|| SimdError::ShapeMismatch("gemm64 B overflow".into()))?;
    let ec = m
        .checked_mul(n)
        .ok_or_else(|| SimdError::ShapeMismatch("gemm64 C overflow".into()))?;
    if a.len() != ea || b.len() != eb {
        return Err(SimdError::LengthMismatch {
            a: a.len(),
            b: if a.len() != ea { ea } else { eb },
        });
    }
    let mut c = vec![0.0f64; ec];
    #[cfg(target_arch = "x86_64")]
    {
        if f.avx2 && f.fma {
            // SAFETY: avx2+fma detected at runtime.
            unsafe { gemm_f64_avx2_fma(a, b, &mut c, m, k, n) };
            return Ok(c);
        }
    }
    let _ = f;
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            let crow = &mut c[i * n..(i + 1) * n];
            let brow = &b[p * n..(p + 1) * n];
            for j in 0..n {
                crow[j] += av * brow[j];
            }
        }
    }
    Ok(c)
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
unsafe fn gemm_f64_avx2_fma(a: &[f64], b: &[f64], c: &mut [f64], m: usize, k: usize, n: usize) {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn inner(a: &[f64], b: &[f64], c: &mut [f64], m: usize, k: usize, n: usize) {
        use std::arch::x86_64::*;
        for i in 0..m {
            let crow = &mut c[i * n..(i + 1) * n];
            for p in 0..k {
                let av = a[i * k + p];
                let va = _mm256_set1_pd(av);
                let brow = &b[p * n..(p + 1) * n];
                let mut j = 0;
                while j + 4 <= n {
                    let vb = _mm256_loadu_pd(brow.as_ptr().add(j));
                    let vc = _mm256_loadu_pd(crow.as_ptr().add(j));
                    _mm256_storeu_pd(crow.as_mut_ptr().add(j), _mm256_fmadd_pd(va, vb, vc));
                    j += 4;
                }
                while j < n {
                    crow[j] += av * brow[j];
                    j += 1;
                }
            }
        }
    }
    inner(a, b, c, m, k, n)
}

/// Vectorized elementwise addition `out[i] = a[i] + b[i]`.
pub fn add_f32(a: &[f32], b: &[f32], f: &CpuFeatures) -> Result<Vec<f32>, SimdError> {
    if a.len() != b.len() {
        return Err(SimdError::LengthMismatch {
            a: a.len(),
            b: b.len(),
        });
    }
    let mut out = vec![0.0f32; a.len()];
    #[cfg(target_arch = "x86_64")]
    {
        if f.avx2 {
            // SAFETY: avx2 detected at runtime.
            unsafe {
                #[target_feature(enable = "avx2")]
                unsafe fn inner(a: &[f32], b: &[f32], out: &mut [f32]) {
                    use std::arch::x86_64::*;
                    let mut i = 0;
                    while i + 8 <= a.len() {
                        let va = _mm256_loadu_ps(a.as_ptr().add(i));
                        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
                        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_add_ps(va, vb));
                        i += 8;
                    }
                    while i < a.len() {
                        out[i] = a[i] + b[i];
                        i += 1;
                    }
                }
                inner(a, b, &mut out);
            }
            return Ok(out);
        }
    }
    let _ = f;
    for i in 0..a.len() {
        out[i] = a[i] + b[i];
    }
    Ok(out)
}

/// Vectorized elementwise multiplication `out[i] = a[i] * b[i]`.
pub fn mul_f32(a: &[f32], b: &[f32], f: &CpuFeatures) -> Result<Vec<f32>, SimdError> {
    if a.len() != b.len() {
        return Err(SimdError::LengthMismatch {
            a: a.len(),
            b: b.len(),
        });
    }
    let mut out = vec![0.0f32; a.len()];
    #[cfg(target_arch = "x86_64")]
    {
        if f.avx2 {
            // SAFETY: avx2 detected at runtime.
            unsafe {
                #[target_feature(enable = "avx2")]
                unsafe fn inner(a: &[f32], b: &[f32], out: &mut [f32]) {
                    use std::arch::x86_64::*;
                    let mut i = 0;
                    while i + 8 <= a.len() {
                        let va = _mm256_loadu_ps(a.as_ptr().add(i));
                        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
                        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(va, vb));
                        i += 8;
                    }
                    while i < a.len() {
                        out[i] = a[i] * b[i];
                        i += 1;
                    }
                }
                inner(a, b, &mut out);
            }
            return Ok(out);
        }
    }
    let _ = f;
    for i in 0..a.len() {
        out[i] = a[i] * b[i];
    }
    Ok(out)
}

/// SiLU activation `x * sigmoid(x)`.
pub fn silu_f32(x: &[f32], _f: &CpuFeatures) -> Vec<f32> {
    x.iter().map(|&v| v / (1.0 + (-v).exp())).collect()
}

/// Tanh-approximation GeLU activation.
pub fn gelu_f32(x: &[f32], _f: &CpuFeatures) -> Vec<f32> {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    x.iter()
        .map(|&v| 0.5 * v * (1.0 + (SQRT_2_OVER_PI * (v + 0.044_715 * v * v * v)).tanh()))
        .collect()
}

/// Scalar reference RMSNorm: `y[i] = (x[i] / sqrt(mean(x^2) + eps)) * gamma[i]`.
pub fn rmsnorm_f32_scalar(x: &[f32], gamma: &[f32], eps: f32) -> Result<Vec<f32>, SimdError> {
    if x.len() != gamma.len() {
        return Err(SimdError::LengthMismatch {
            a: x.len(),
            b: gamma.len(),
        });
    }
    if x.is_empty() {
        return Ok(Vec::new());
    }
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    Ok(x.iter().zip(gamma).map(|(&v, &g)| v * inv * g).collect())
}

/// SIMD RMSNorm with runtime AVX2+FMA dispatch.
pub fn rmsnorm_f32(
    x: &[f32],
    gamma: &[f32],
    eps: f32,
    f: &CpuFeatures,
) -> Result<Vec<f32>, SimdError> {
    if x.len() != gamma.len() {
        return Err(SimdError::LengthMismatch {
            a: x.len(),
            b: gamma.len(),
        });
    }
    if x.is_empty() {
        return Ok(Vec::new());
    }
    #[cfg(target_arch = "x86_64")]
    {
        if f.avx2 && f.fma {
            let mut out = vec![0.0f32; x.len()];
            // SAFETY: avx2+fma detected at runtime.
            unsafe {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn inner(x: &[f32], gamma: &[f32], eps: f32, out: &mut [f32]) {
                    use std::arch::x86_64::*;
                    let n = x.len();
                    let mut acc = _mm256_setzero_ps();
                    let mut i = 0;
                    while i + 8 <= n {
                        let vx = _mm256_loadu_ps(x.as_ptr().add(i));
                        acc = _mm256_fmadd_ps(vx, vx, acc);
                        i += 8;
                    }
                    let mut ss = hsum256(acc);
                    while i < n {
                        ss += x[i] * x[i];
                        i += 1;
                    }
                    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
                    let vinv = _mm256_set1_ps(inv);
                    let mut j = 0;
                    while j + 8 <= n {
                        let vx = _mm256_loadu_ps(x.as_ptr().add(j));
                        let vg = _mm256_loadu_ps(gamma.as_ptr().add(j));
                        let vy = _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vg);
                        _mm256_storeu_ps(out.as_mut_ptr().add(j), vy);
                        j += 8;
                    }
                    while j < n {
                        out[j] = x[j] * inv * gamma[j];
                        j += 1;
                    }
                }
                inner(x, gamma, eps, &mut out);
            }
            return Ok(out);
        }
    }
    let _ = f;
    rmsnorm_f32_scalar(x, gamma, eps)
}

/// Stable Softmax with max-subtraction and SIMD normalization.
pub fn softmax_f32(x: &[f32], f: &CpuFeatures) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let max_val = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut out: Vec<f32> = x.iter().map(|&v| (v - max_val).exp()).collect();
    let sum: f32 = out.iter().sum();
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    #[cfg(target_arch = "x86_64")]
    {
        if f.avx2 {
            // SAFETY: avx2 detected at runtime.
            unsafe {
                #[target_feature(enable = "avx2")]
                unsafe fn scale(out: &mut [f32], inv: f32) {
                    use std::arch::x86_64::*;
                    let vinv = _mm256_set1_ps(inv);
                    let mut i = 0;
                    while i + 8 <= out.len() {
                        let v = _mm256_loadu_ps(out.as_ptr().add(i));
                        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(v, vinv));
                        i += 8;
                    }
                    while i < out.len() {
                        out[i] *= inv;
                        i += 1;
                    }
                }
                scale(&mut out, inv);
            }
            return out;
        }
    }
    let _ = f;
    for v in &mut out {
        *v *= inv;
    }
    out
}

/// BitNet 1.58-bit ternary matrix-vector product (`y = W_ternary * x`) using
/// AVX2 sign/mask unpacking for 2-bit packed trits (`0=-1, 1=0, 2=+1`).
pub fn matvec_ternary_avx2(
    packed: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    f: &CpuFeatures,
) -> Result<Vec<f32>, SimdError> {
    let n = ternary_size(rows, cols)?;
    check_packed_len(packed, n)?;
    if scales.len() != rows {
        return Err(SimdError::LengthMismatch {
            a: scales.len(),
            b: rows,
        });
    }
    if x.len() != cols {
        return Err(SimdError::LengthMismatch {
            a: x.len(),
            b: cols,
        });
    }
    check_empty_ternary_rows(rows, cols)?;
    #[cfg(target_arch = "x86_64")]
    {
        if f.avx2 && cols >= 8 && cols.is_multiple_of(4) {
            let mut y = vec![0.0f32; rows];
            // Validate all 2-bit lanes reject code 3 first.
            let mut invalid = false;
            let row_bytes = cols / 4;
            for r in 0..rows {
                let row_p = &packed[r * row_bytes..(r + 1) * row_bytes];
                // SAFETY: avx2 detected at runtime, row_p and x bounds checked.
                let sum = unsafe {
                    #[target_feature(enable = "avx2")]
                    unsafe fn dot_row(rp: &[u8], x: &[f32], bad: &mut bool) -> f32 {
                        use std::arch::x86_64::*;
                        let mut acc = _mm256_setzero_ps();
                        let mut c = 0usize;
                        let mut bi = 0usize;
                        while c + 8 <= x.len() {
                            let b0 = rp[bi];
                            let b1 = rp[bi + 1];
                            let codes = [
                                (b0 & 3) as i32 - 1,
                                ((b0 >> 2) & 3) as i32 - 1,
                                ((b0 >> 4) & 3) as i32 - 1,
                                ((b0 >> 6) & 3) as i32 - 1,
                                (b1 & 3) as i32 - 1,
                                ((b1 >> 2) & 3) as i32 - 1,
                                ((b1 >> 4) & 3) as i32 - 1,
                                ((b1 >> 6) & 3) as i32 - 1,
                            ];
                            for &v in &codes {
                                if v == 2 {
                                    *bad = true;
                                }
                            }
                            let vc = _mm256_cvtepi32_ps(_mm256_setr_epi32(
                                codes[0], codes[1], codes[2], codes[3], codes[4], codes[5],
                                codes[6], codes[7],
                            ));
                            let vx = _mm256_loadu_ps(x.as_ptr().add(c));
                            acc = _mm256_add_ps(acc, _mm256_mul_ps(vc, vx));
                            c += 8;
                            bi += 2;
                        }
                        let mut s = hsum256(acc);
                        while c < x.len() {
                            let byte = rp[c / 4];
                            let code = ((byte >> (2 * (c % 4))) & 3) as i32 - 1;
                            if code == 2 {
                                *bad = true;
                            } else {
                                s += (code as f32) * x[c];
                            }
                            c += 1;
                        }
                        s
                    }
                    dot_row(row_p, x, &mut invalid)
                };
                if invalid {
                    return Err(SimdError::ShapeMismatch("invalid ternary code 3".into()));
                }
                y[r] = sum * scales[r];
            }
            return Ok(y);
        }
    }
    let _ = f;
    matvec_ternary(packed, scales, rows, cols, x)
}

/// BitNet 1.58-bit ternary GEMM: `Y[batch, out_rows] = X[batch, cols] * W_ternary[out_rows, cols]^T`.
pub fn gemm_ternary_avx2(
    packed: &[u8],
    scales: &[f32],
    out_rows: usize,
    cols: usize,
    x_batch: &[f32],
    batch: usize,
    f: &CpuFeatures,
) -> Result<Vec<f32>, SimdError> {
    let bx = batch
        .checked_mul(cols)
        .ok_or_else(|| SimdError::ShapeMismatch("ternary gemm batch overflow".into()))?;
    if x_batch.len() != bx {
        return Err(SimdError::LengthMismatch {
            a: x_batch.len(),
            b: bx,
        });
    }
    let mut out = Vec::with_capacity(
        batch
            .checked_mul(out_rows)
            .ok_or_else(|| SimdError::ShapeMismatch("ternary gemm out overflow".into()))?,
    );
    for b in 0..batch {
        let row = &x_batch[b * cols..(b + 1) * cols];
        out.extend_from_slice(&matvec_ternary_avx2(
            packed, scales, out_rows, cols, row, f,
        )?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::detect;
    use std::time::Duration;

    fn feats() -> CpuFeatures {
        detect(Duration::from_secs(5)).features
    }

    #[test]
    fn dot_matches_scalar_on_integer_inputs_all_lengths() {
        let f = feats();
        for n in [0usize, 1, 7, 8, 9, 31, 32, 33, 64, 100, 257] {
            let a: Vec<f32> = (0..n).map(|i| (i % 7) as f32 - 3.0).collect();
            let b: Vec<f32> = (0..n).map(|i| (i % 5) as f32 + 1.0).collect();
            assert_eq!(
                dot(&a, &b, &f).unwrap(),
                dot_scalar(&a, &b).unwrap(),
                "n={n}"
            );
        }
    }

    #[test]
    fn matvec_matches_scalar() {
        let f = feats();
        for (rows, cols) in [(0usize, 5usize), (1, 1), (3, 7), (8, 8), (5, 33), (16, 64)] {
            let m: Vec<f32> = (0..rows * cols).map(|i| (i % 3) as f32 - 1.0).collect();
            let x: Vec<f32> = (0..cols).map(|i| (i % 4) as f32 - 1.5).collect();
            assert_eq!(
                matvec(&m, rows, cols, &x, &f).unwrap(),
                matvec_scalar(&m, rows, cols, &x).unwrap(),
                "{rows}x{cols}"
            );
        }
    }

    #[test]
    fn dot_i8_matches_scalar_exactly() {
        let f = feats();
        for n in [0usize, 1, 3, 31, 32, 33, 63, 64, 100, 1000] {
            let a: Vec<i8> = (0..n)
                .map(|i| (((i * 37) % 255) as i32 - 127) as i8)
                .collect();
            let b: Vec<i8> = (0..n)
                .map(|i| (((i * 91 + 13) % 255) as i32 - 127) as i8)
                .collect();
            assert_eq!(
                dot_i8(&a, &b, &f).unwrap(),
                dot_i8_scalar(&a, &b).unwrap(),
                "n={n} kind={:?}",
                int8_kernel(&f)
            );
        }
    }

    #[test]
    fn length_mismatches_are_errors() {
        let f = feats();
        assert!(dot(&[1.0], &[1.0, 2.0], &f).is_err());
        assert!(dot_i8(&[1], &[1, 2], &f).is_err());
        assert!(matvec(&[1.0, 2.0], 1, 2, &[1.0], &f).is_err());
        assert!(matvec(&[1.0], 1, 2, &[1.0, 2.0], &f).is_err());
    }

    #[test]
    fn bf16_dot_within_tolerance_of_f32() {
        // deterministic pseudo-random f32 inputs in [-2, 2)
        let mut s: u32 = 0x2545_F491;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s >> 8) as f32) / 16_777_216.0 * 4.0 - 2.0
        };
        let a32: Vec<f32> = (0..128).map(|_| next()).collect();
        let b32: Vec<f32> = (0..128).map(|_| next()).collect();
        let a = quantize_bf16(&a32);
        let b = quantize_bf16(&b32);
        let reference = dot_scalar(&a32, &b32).unwrap();
        let got = dot_bf16(&a, &b).unwrap();
        // BF16 has 8 mantissa bits; relative error bound ~2^-7 per product
        let tol = reference.abs() * 0.02 + 0.05;
        assert!(
            (got - reference).abs() <= tol,
            "bf16 dot {got} vs f32 {reference} tol {tol}"
        );
        // exact on values representable in BF16 (small integers)
        let ai = quantize_bf16(&[1.0, 2.0, 3.0, -4.0]);
        let bi = quantize_bf16(&[5.0, -1.0, 2.0, 1.0]);
        assert_eq!(dot_bf16(&ai, &bi).unwrap(), 5.0 - 2.0 + 6.0 - 4.0);
    }

    #[test]
    fn fp16_dot_within_tolerance_of_f32() {
        let mut s: u32 = 0x9E37_79B9;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s >> 8) as f32) / 16_777_216.0 * 2.0 - 1.0
        };
        let a32: Vec<f32> = (0..64).map(|_| next()).collect();
        let b32: Vec<f32> = (0..64).map(|_| next()).collect();
        let a = quantize_fp16(&a32);
        let b = quantize_fp16(&b32);
        let reference = dot_scalar(&a32, &b32).unwrap();
        let got = dot_fp16(&a, &b).unwrap();
        let tol = reference.abs() * 0.005 + 0.01;
        assert!(
            (got - reference).abs() <= tol,
            "fp16 dot {got} vs f32 {reference} tol {tol}"
        );
        // matvec smoke: identity matrix in FP16
        let id = quantize_fp16(&[1.0, 0.0, 0.0, 1.0]);
        assert_eq!(
            matvec_fp16(&id, 2, 2, &[3.0, -2.0]).unwrap(),
            vec![3.0, -2.0]
        );
    }

    #[test]
    fn bf16_matvec_and_length_errors() {
        let m = quantize_bf16(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(
            matvec_bf16(&m, 2, 3, &[1.0, 1.0, 1.0]).unwrap(),
            vec![6.0, 15.0]
        );
        assert!(dot_bf16(&[0; 2], &[0; 3]).is_err());
        assert!(dot_fp16(&[0; 2], &[0; 3]).is_err());
        assert!(matvec_bf16(&m, 2, 3, &[1.0]).is_err());
        assert!(matvec_fp16(&m, 2, 3, &[1.0]).is_err());
    }

    #[test]
    fn int8_quantize_matvec_within_tolerance() {
        let f = feats();
        let m: Vec<f32> = (0..48)
            .map(|i| ((i * 37 % 13) as f32 - 6.0) * 0.3)
            .collect();
        let x: Vec<f32> = (0..8).map(|i| ((i * 11 % 7) as f32 - 3.0) * 0.5).collect();
        let (q, scales) = quantize_i8_per_row(&m, 6, 8).unwrap();
        let xq_max = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let xs = if xq_max > 0.0 { xq_max / 127.0 } else { 1.0 };
        let xq: Vec<i8> = x
            .iter()
            .map(|v| (v / xs).round().clamp(-127.0, 127.0) as i8)
            .collect();
        let yq = matvec_i8(&q, &scales, 6, 8, &xq, &f).unwrap();
        // undo activation scale: matvec_i8 applied only weight scales
        let yq: Vec<f32> = yq.iter().map(|v| v * xs).collect();
        let yr = matvec_scalar(&m, 6, 8, &x).unwrap();
        for r in 0..6 {
            let tol = yr[r].abs() * 0.02 + 0.05;
            assert!(
                (yq[r] - yr[r]).abs() <= tol,
                "row {r}: {} vs {}",
                yq[r],
                yr[r]
            );
        }
        // dequantize roundtrip error <= half a step per element
        let dq = dequantize_i8(&q, &scales, 6, 8).unwrap();
        for i in 0..48 {
            assert!((dq[i] - m[i]).abs() <= scales[i / 8] * 0.51 + 1e-6);
        }
        assert!(quantize_i8_per_row(&[1.0], 2, 2).is_err());
    }

    #[test]
    fn int4_pack_unpack_roundtrip_and_bounds() {
        let codes: Vec<i8> = (-8..=7).collect();
        assert_eq!(
            unpack_int4(&pack_int4(&codes).unwrap(), codes.len()).unwrap(),
            codes
        );
        // odd tail
        assert_eq!(
            unpack_int4(&pack_int4(&[1, -2, 3]).unwrap(), 3).unwrap(),
            vec![1, -2, 3]
        );
        assert!(pack_int4(&[8]).is_err());
        assert!(pack_int4(&[-9]).is_err());
        assert!(unpack_int4(&[0], 3).is_err());
        // quantized matrix: packed size is ceil(n/2)
        let m: Vec<f32> = (0..24).map(|i| ((i % 9) as f32 - 4.0) * 0.25).collect();
        let (packed, scales) = quantize_int4_packed(&m, 3, 8).unwrap();
        assert_eq!(packed.len(), 12);
        let codes = unpack_int4(&packed, 24).unwrap();
        assert!(codes.iter().all(|&c| (-7..=7).contains(&c)));
        for i in 0..24 {
            let dq = codes[i] as f32 * scales[i / 8];
            assert!((dq - m[i]).abs() <= scales[i / 8] * 0.51 + 1e-6, "{i}");
        }
    }

    #[test]
    fn dispatch_uses_detected_features_only() {
        let f = CpuFeatures {
            avx2: true,
            fma: true,
            avx_vnni: true,
            ..Default::default()
        };
        assert_eq!(fp32_kernel(&f), KernelKind::Avx2Fma);
        assert_eq!(int8_kernel(&f), KernelKind::AvxVnni);
        assert_eq!(fp32_kernel(&CpuFeatures::default()), KernelKind::Scalar);
        assert_eq!(int8_kernel(&CpuFeatures::default()), KernelKind::Scalar);
        let a = vec![2.0f32; 40];
        let b = vec![3.0f32; 40];
        assert_eq!(dot(&a, &b, &f).unwrap(), dot_scalar(&a, &b).unwrap() + 0.0);
    }

    #[test]
    fn group_quant_roundtrip_and_matvec() {
        let f = feats();
        let m: Vec<f32> = (0..32).map(|i| (i as f32) * 0.1 - 1.5).collect();
        let (q, scales, gpr) = quantize_i8_groups(&m, 2, 16, 4).unwrap();
        assert_eq!(gpr, 4);
        let dq = dequantize_i8_groups(&q, &scales, gpr, 2, 16, 4).unwrap();
        for i in 0..32 {
            assert!((dq[i] - m[i]).abs() <= scales[i / 4] * 0.51 + 1e-6, "{i}");
        }
        // matvec with quantized activation matches dequantized-weight matvec
        // up to activation quantization error (bounded by activation scale).
        let x: Vec<f32> = (0..16).map(|i| (i as f32) * 0.05 - 0.3).collect();
        let (xq, xs) = quantize_i8_per_row(&x, 1, 16).unwrap();
        let y = matvec_i8_groups(&q, &scales, gpr, 2, 16, 4, &xq, &f).unwrap();
        for r in 0..2 {
            // y is in quantized-activation units (weight scales applied,
            // activation scale not), matching matvec_i8. Compare against
            // the dequantized-weight dot with the quantized activation.
            let yref_q: f32 = dq[r * 16..(r + 1) * 16]
                .iter()
                .zip(&xq[0..16])
                .map(|(a, &b)| a * b as f32)
                .sum();
            let tol =
                scales[r * gpr..(r + 1) * gpr].iter().copied().sum::<f32>() * 32.0 * xs[0] + 0.05;
            assert!(
                (y[r] - yref_q).abs() <= tol,
                "row {r}: {} vs {yref_q}",
                y[r]
            );
        }
        assert!(quantize_i8_groups(&m, 2, 16, 0).is_err());
        assert!(dequantize_i8_groups(&q, &scales, gpr, 2, 15, 4).is_err());
        assert!(matvec_i8_groups(&q, &scales, gpr, 2, 16, 4, &[0i8; 15], &f).is_err());
    }

    #[test]
    fn ternary_flat_groups_and_stats() {
        let m = [-1., 1., 3., -3., 0., 0.];
        let (p, s) = quantize_ternary_grouped(&m, 2, 3, 4, 0.25).unwrap();
        assert_eq!(s, [2., 0.25]);
        assert_eq!(p, [0b00101000, 0b0101]);
        let stats = ternary_stats(&p, 6, s.len()).unwrap();
        assert_eq!((stats.negative, stats.zero, stats.positive), (2, 2, 2));
        assert_eq!(stats.bits_per_weight, 80. / 6.);
        assert_eq!(ternary_stats(&[], 0, 0).unwrap().bits_per_weight, 0.);
        assert_eq!(quantize_ternary_packed(&[], 2, 0).unwrap().1, [1., 1.]);
        assert!(quantize_ternary_grouped(&[], 2, 0, 1, 1.)
            .unwrap()
            .1
            .is_empty());
        assert_eq!(matvec_ternary(&[], &[1., 1.], 2, 0, &[]).unwrap(), [0., 0.]);
    }

    #[test]
    fn ternary_numeric_limits() {
        for v in [f32::MAX, f32::from_bits(1)] {
            let (p, s) =
                quantize_ternary_grouped(&[v, -v], 1, 2, usize::MAX, f32::from_bits(1)).unwrap();
            assert_eq!(s, [v]);
            assert_eq!(unpack_ternary(&p, 2).unwrap(), [1, -1]);
        }
        let (p, s) = quantize_ternary_grouped(&[0.1, -0.5], 1, 2, 2, 1.).unwrap();
        assert_eq!(s, [1.]);
        assert_eq!(unpack_ternary(&p, 2).unwrap(), [0, -1]);
    }

    #[test]
    fn ternary_packed_matvec_reference() {
        let m = [
            1., 0., -2., 3., 4., -1., 0., 2., -4., 1., 3., 0., 1., 2., -1.,
        ];
        let x = [1., 2., -1., 3., 4.];
        for g in 1..=17 {
            let (p, s) = quantize_ternary_grouped(&m, 3, 5, g, 0.01).unwrap();
            let codes = unpack_ternary(&p, m.len()).unwrap();
            let y = matvec_ternary_grouped(&p, &s, 3, 5, g, &x).unwrap();
            for (r, &v) in y.iter().enumerate() {
                let expected = (5 * r..5 * r + 5)
                    .map(|i| codes[i] as f32 * s[i / g] * x[i % 5])
                    .sum::<f32>();
                assert!((v - expected).abs() < 1e-5);
            }
            if g == 5 {
                assert_eq!(matvec_ternary(&p, &s, 3, 5, &x).unwrap(), y);
            }
        }
    }

    #[test]
    fn ternary_rejects_invalid_inputs() {
        for eps in [0., -1., f32::NAN, f32::INFINITY] {
            assert!(quantize_ternary_grouped(&[], 0, 0, 1, eps).is_err());
        }
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(quantize_ternary_packed(&[v], 1, 1).is_err());
        }
        assert!(quantize_ternary_grouped(&[], 1, 1, 1, 1.).is_err());
        assert!(quantize_ternary_grouped(&[], 0, 0, 0, 1.).is_err());
        assert!(quantize_ternary_grouped(&[], usize::MAX, 2, 1, 1.).is_err());
        assert!(quantize_ternary_packed(&[], usize::MAX, 0).is_err());
        assert!(ternary_stats(&[], 0, usize::MAX).is_err());
        assert!(ternary_stats(&[3], 1, 1).is_err());
        assert!(dot_ternary(&[], &[1.]).is_err());
        assert!(dot_ternary(&[1], &[f32::NAN]).is_err());
        assert!(dot_ternary(&[10], &[f32::MAX, f32::MAX]).is_err());
        assert!(matvec_ternary(&[2], &[2.], 1, 1, &[f32::MAX]).is_err());
        assert!(quantize_ternary_packed(&[], (1 << 20) + 1, 0).is_err());
        assert_eq!(dot_ternary(&[0xfe], &[1.]).unwrap(), 1.);
        assert!(dot_ternary(&[0xfe], &[1., 1.]).is_err());
        assert!(matvec_ternary(&[3], &[1.], 1, 1, &[1.]).is_err());
        assert!(matvec_ternary_grouped(&[0], &[], 1, 1, 1, &[1.]).is_err());
        assert!(matvec_ternary_grouped(&[], &[], usize::MAX, 0, 1, &[]).is_err());
    }

    #[test]
    fn ternary_pack_roundtrip_and_dot() {
        let codes: Vec<i8> = (0..13).map(|i| (i % 3) as i8 - 1).collect();
        let packed = pack_ternary(&codes).unwrap();
        assert_eq!(packed.len(), 4); // ceil(13/4)
        assert_eq!(unpack_ternary(&packed, 13).unwrap(), codes);
        assert!(pack_ternary(&[2]).is_err());
        assert!(unpack_ternary(&[0b11], 1).is_err()); // code 3 invalid
        assert!(unpack_ternary(&[], 1).is_err());
        let x: Vec<f32> = (0..13).map(|i| i as f32 * 0.25).collect();
        let expect: f32 = codes.iter().zip(&x).map(|(&c, &v)| c as f32 * v).sum();
        assert_eq!(dot_ternary(&packed, &x).unwrap(), expect);
        // quantize: codes in {-1,0,1}. 3-level means clamped values can
        // be off by (|w|/scale - 1) scales plus the half-step rounding
        // error; the bound accounts for both.
        let m: Vec<f32> = vec![0.9, -0.8, 0.05, 0.0, 1.7, -1.2, 0.3, -0.29];
        let (p, scales) = quantize_ternary_packed(&m, 1, 8).unwrap();
        let c = unpack_ternary(&p, 8).unwrap();
        assert!(c.iter().all(|&v| (-1..=1).contains(&v)));
        for i in 0..8 {
            let ratio = (m[i] / scales[0]).abs();
            let bound = scales[0] * ((ratio - 1.0).max(0.0) + 0.51) + 1e-6;
            assert!(
                (c[i] as f32 * scales[0] - m[i]).abs() <= bound,
                "{i} bound={bound}"
            );
        }
        assert!(quantize_ternary_packed(&m, 1, 7).is_err());
    }
}
