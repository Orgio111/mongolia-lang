//! 1.58-bit ternary ({-1, 0, +1}) packing and branchless AVX2 CPU matmul kernel.
//!
//! Two packed formats:
//! - 2-bit SIMD-friendly: 4 trits/byte (`00=0`, `01=+1`, `11=-1`).
//! - 5-trit dense base-3: 5 trits/byte (`(t+1) in {0,1,2}` -> `1.6 bits/weight`).

#[inline]
pub fn encode_trit_2bit(t: i8) -> u8 {
    match t {
        1 => 0b01,
        -1 => 0b11,
        _ => 0b00,
    }
}

#[inline]
pub fn decode_trit_2bit(code: u8) -> i8 {
    match code & 0b11 {
        0b01 => 1,
        0b11 => -1,
        _ => 0,
    }
}

pub fn pack_2bit(trits: &[i8]) -> Vec<u8> {
    let nbytes = trits.len().div_ceil(4);
    let mut out = vec![0u8; nbytes];
    for (i, &t) in trits.iter().enumerate() {
        out[i / 4] |= encode_trit_2bit(t) << ((i % 4) * 2);
    }
    out
}

pub fn unpack_2bit(packed: &[u8], count: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(count.min(packed.len().saturating_mul(4)));
    for i in 0..count {
        let byte = packed.get(i / 4).copied().unwrap_or(0);
        let code = (byte >> ((i % 4) * 2)) & 0b11;
        out.push(decode_trit_2bit(code));
    }
    out
}

pub fn unpack_2bit_checked(packed: &[u8], count: usize) -> Result<Vec<i8>, &'static str> {
    if packed.len() < count.div_ceil(4) {
        return Err("packed 2-bit buffer too short for requested count");
    }
    Ok(unpack_2bit(packed, count))
}

/// Packs 5 trits per byte in base-3 (3^5 = 243 <= 255 -> 1.60 bits/weight).
pub fn pack_5trit(trits: &[i8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(trits.len().div_ceil(5));
    for chunk in trits.chunks(5) {
        let mut val = 0u8;
        let mut mul = 1u8;
        for &t in chunk {
            let d = (t.clamp(-1, 1) + 1) as u8;
            val += d * mul;
            mul = mul.saturating_mul(3);
        }
        out.push(val);
    }
    out
}

pub fn unpack_5trit(packed: &[u8], count: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(count);
    for &byte in packed {
        let mut val = byte;
        for _ in 0..5 {
            if out.len() >= count {
                break;
            }
            let d = (val % 3) as i8;
            out.push(d - 1);
            val /= 3;
        }
    }
    out
}

/// Computes `out[m, n] = gamma * (x[m, k] @ W[n, k]^T)` using 2-bit packed ternary weights.
/// Each row of `W` is packed independently into `row_bytes = ceil(k / 4)` bytes.
pub fn ternary_matmul_scalar(
    x: &[f32],
    w_packed_2bit: &[u8],
    gamma: f32,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) -> Result<(), &'static str> {
    let row_bytes = k.div_ceil(4);
    let (Some(x_len), Some(w_len), Some(out_len)) =
        (m.checked_mul(k), n.checked_mul(row_bytes), m.checked_mul(n))
    else {
        return Err("ternary_matmul dimension overflow");
    };
    if x.len() != x_len || w_packed_2bit.len() != w_len || out.len() != out_len {
        return Err("ternary_matmul buffer shape mismatch");
    }
    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        let out_r = &mut out[r * n..(r + 1) * n];
        for c in 0..n {
            let wc = &w_packed_2bit[c * row_bytes..(c + 1) * row_bytes];
            let mut acc = 0.0f32;
            let mut j = 0usize;
            for &byte in wc {
                for shift in (0..8).step_by(2) {
                    if j >= k {
                        break;
                    }
                    let code = (byte >> shift) & 0b11;
                    // Branchless bit tricks: is_nonzero * (is_neg ? -x : +x)
                    let nz = (code & 0b01) as i32;
                    let neg = ((code >> 1) & 0b01) as i32;
                    let sign = (nz - 2 * (nz & neg)) as f32;
                    acc += sign * xr[j];
                    j += 1;
                }
            }
            out_r[c] = acc * gamma;
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ternary_dot_avx2(xr: *const f32, wc: *const u8, k: usize, row_bytes: usize) -> f32 {
    use std::arch::x86_64::*;

    let mut acc = _mm256_setzero_ps();
    let mut j = 0usize;
    let mut b_idx = 0usize;
    let shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    let one = _mm256_set1_epi32(1);
    let two = _mm256_set1_epi32(2);

    while j + 8 <= k && b_idx + 2 <= row_bytes {
        let packed16 = (*wc.add(b_idx) as i32) | ((*wc.add(b_idx + 1) as i32) << 8);
        let pvec = _mm256_set1_epi32(packed16);
        let codes = _mm256_and_si256(_mm256_srlv_epi32(pvec, shifts), _mm256_set1_epi32(3));
        let nz = _mm256_and_si256(codes, one);
        let neg = _mm256_and_si256(_mm256_srli_epi32(codes, 1), one);
        let sign_i = _mm256_sub_epi32(nz, _mm256_mullo_epi32(two, _mm256_and_si256(nz, neg)));
        let sign_f = _mm256_cvtepi32_ps(sign_i);
        let xv = _mm256_loadu_ps(xr.add(j));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(sign_f, xv));
        j += 8;
        b_idx += 2;
    }

    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut sum: f32 = tmp.iter().sum();

    while j < k {
        let byte = *wc.add(j / 4);
        let shift = (j % 4) * 2;
        let code = (byte >> shift) & 0b11;
        let nz = (code & 0b01) as i32;
        let neg = ((code >> 1) & 0b01) as i32;
        let sign = (nz - 2 * (nz & neg)) as f32;
        sum += sign * *xr.add(j);
        j += 1;
    }
    sum
}

/// Dispatches AVX2 branchless ternary matmul when available, else scalar.
pub fn ternary_matmul_f32(
    x: &[f32],
    w_packed_2bit: &[u8],
    gamma: f32,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) -> Result<(), &'static str> {
    let row_bytes = k.div_ceil(4);
    let (Some(x_len), Some(w_len), Some(out_len)) =
        (m.checked_mul(k), n.checked_mul(row_bytes), m.checked_mul(n))
    else {
        return Err("ternary_matmul dimension overflow");
    };
    if x.len() != x_len || w_packed_2bit.len() != w_len || out.len() != out_len {
        return Err("ternary_matmul buffer shape mismatch");
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        unsafe {
            for r in 0..m {
                let xr = x.as_ptr().add(r * k);
                let out_r = &mut out[r * n..(r + 1) * n];
                for (c, dst) in out_r.iter_mut().enumerate() {
                    let wc = w_packed_2bit.as_ptr().add(c * row_bytes);
                    *dst = ternary_dot_avx2(xr, wc, k, row_bytes) * gamma;
                }
            }
        }
        return Ok(());
    }
    ternary_matmul_scalar(x, w_packed_2bit, gamma, m, k, n, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_both_formats() {
        let trits: Vec<i8> = (0..137).map(|i| ((i % 3) as i8) - 1).collect();
        assert_eq!(unpack_2bit(&pack_2bit(&trits), trits.len()), trits);
        assert_eq!(unpack_5trit(&pack_5trit(&trits), trits.len()), trits);
        assert!(pack_5trit(&trits).len() < pack_2bit(&trits).len());
    }

    #[test]
    fn ternary_matmul_matches_dense_fp32() {
        let (m, k, n): (usize, usize, usize) = (5, 73, 19);
        let gamma = 0.37f32;
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.125)
            .collect();
        let row_bytes = k.div_ceil(4);
        let mut w_dense = Vec::with_capacity(n * k);
        let mut w_packed = Vec::with_capacity(n * row_bytes);
        for c in 0..n {
            let row: Vec<i8> = (0..k).map(|j| (((c * 13 + j * 7) % 3) as i8) - 1).collect();
            w_dense.extend_from_slice(&row);
            w_packed.extend(pack_2bit(&row));
        }
        let mut out_ref = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f32;
                for j in 0..k {
                    acc += x[r * k + j] * (w_dense[c * k + j] as f32);
                }
                out_ref[r * n + c] = acc * gamma;
            }
        }
        let mut out_fast = vec![0.0f32; m * n];
        ternary_matmul_f32(&x, &w_packed, gamma, m, k, n, &mut out_fast).unwrap();
        let mut out_scalar = vec![0.0f32; m * n];
        ternary_matmul_scalar(&x, &w_packed, gamma, m, k, n, &mut out_scalar).unwrap();
        let max_err = out_ref
            .iter()
            .zip(&out_fast)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "max_err={max_err}");
        let max_err_sc = out_ref
            .iter()
            .zip(&out_scalar)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_sc < 1e-5, "max_err_sc={max_err_sc}");
    }

    #[test]
    fn unpack_2bit_truncated_and_matmul_overflow() {
        let unpacked = unpack_2bit(&[0b01_00_11_01], 10);
        assert_eq!(unpacked.len(), 10);
        assert_eq!(&unpacked[4..], &[0, 0, 0, 0, 0, 0]);
        assert!(unpack_2bit_checked(&[0b01], 5).is_err());
        assert!(unpack_2bit_checked(&[0b01, 0b00], 5).is_ok());
        assert!(ternary_matmul_scalar(&[], &[], 1.0, usize::MAX, 2, 1, &mut []).is_err());
        assert!(ternary_matmul_f32(&[], &[], 1.0, usize::MAX, 2, 1, &mut []).is_err());
    }
}
