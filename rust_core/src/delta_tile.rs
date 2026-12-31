//! Delta-Tile frame differencer for video and OS screen streams.
//!
//! Emits only tiles where RMS(F_t - F_{t-1}) > eps, reducing compute 10-50x
//! on mostly-static screen/UI frames. AVX2 and scalar paths match identically.

#[derive(Clone, Debug, PartialEq)]
pub struct DeltaTile {
    pub tile_x: u16,
    pub tile_y: u16,
    pub rms_diff: f32,
    pub payload: Vec<u8>,
}

#[inline]
fn row_ssd_scalar(prev: &[u8], curr: &[u8]) -> u64 {
    let mut sum = 0u64;
    for (&a, &b) in prev.iter().zip(curr.iter()) {
        let d = a as i32 - b as i32;
        sum += (d * d) as u64;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn row_ssd_avx2(prev: &[u8], curr: &[u8]) -> u64 {
    use std::arch::x86_64::*;

    let len = prev.len();
    let mut i = 0usize;
    let mut acc = _mm256_setzero_si256();
    while i + 16 <= len {
        let a = _mm_loadu_si128(prev.as_ptr().add(i) as *const __m128i);
        let b = _mm_loadu_si128(curr.as_ptr().add(i) as *const __m128i);
        let a16 = _mm256_cvtepu8_epi16(a);
        let b16 = _mm256_cvtepu8_epi16(b);
        let diff = _mm256_sub_epi16(a16, b16);
        let sq = _mm256_madd_epi16(diff, diff); // sums pairs into 8 x i32
                                                // Widen to i64 safely to avoid overflow on long rows.
        let lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sq));
        let hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sq, 1));
        acc = _mm256_add_epi64(acc, lo);
        acc = _mm256_add_epi64(acc, hi);
        i += 16;
    }
    let mut buf = [0i64; 4];
    _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, acc);
    let mut total = (buf[0] + buf[1] + buf[2] + buf[3]) as u64;
    if i < len {
        total += row_ssd_scalar(&prev[i..], &curr[i..]);
    }
    total
}

#[inline]
fn row_ssd(prev: &[u8], curr: &[u8], use_avx2: bool) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx2 {
            return unsafe { row_ssd_avx2(prev, curr) };
        }
    }
    let _ = use_avx2;
    row_ssd_scalar(prev, curr)
}

/// Computes changed tiles between two tightly-packed HxWxC u8 frames.
/// Returns Err on dimension mismatch or zero tile_size/channels.
pub fn diff_frames(
    prev: &[u8],
    curr: &[u8],
    height: usize,
    width: usize,
    channels: usize,
    tile_size: usize,
    eps: f32,
) -> Result<Vec<DeltaTile>, &'static str> {
    if tile_size == 0 || channels == 0 || height == 0 || width == 0 || eps.is_nan() || eps < 0.0 {
        return Err("dimensions, channels, tile_size must be positive and eps non-negative");
    }
    if height > u16::MAX as usize || width > u16::MAX as usize {
        return Err("frame dimensions exceed u16 coordinate range");
    }
    let expected = height
        .checked_mul(width)
        .and_then(|v| v.checked_mul(channels))
        .ok_or("frame size overflow")?;
    if prev.len() != expected || curr.len() != expected {
        return Err("frame buffer length does not match height*width*channels");
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let stride = width.checked_mul(channels).ok_or("row stride overflow")?;
    let mut changed = Vec::new();
    let mut y = 0usize;
    while y < height {
        let th = (height - y).min(tile_size);
        let mut x = 0usize;
        while x < width {
            let tw = (width - x).min(tile_size);
            let row_bytes = tw * channels;
            let mut ssd = 0u64;
            for r in 0..th {
                let off = (y + r) * stride + x * channels;
                ssd += row_ssd(
                    &prev[off..off + row_bytes],
                    &curr[off..off + row_bytes],
                    use_avx2,
                );
            }
            let count = (th * row_bytes) as f64;
            let rms = (ssd as f64 / count).sqrt() as f32;
            if rms > eps {
                let mut payload = Vec::with_capacity(th * row_bytes);
                for r in 0..th {
                    let off = (y + r) * stride + x * channels;
                    payload.extend_from_slice(&curr[off..off + row_bytes]);
                }
                changed.push(DeltaTile {
                    tile_x: x as u16,
                    tile_y: y as u16,
                    rms_diff: rms,
                    payload,
                });
            }
            x += tile_size;
        }
        y += tile_size;
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_screen_delta_compression() {
        let (h, w, c, ts) = (128, 128, 3, 16);
        let prev = vec![20u8; h * w * c];
        let mut curr = prev.clone();
        // Mutate a single 8x8 patch inside tile (32, 48).
        for y in 48..56 {
            for x in 32..40 {
                let off = (y * w + x) * c;
                curr[off] = 220;
                curr[off + 1] = 180;
                curr[off + 2] = 60;
            }
        }
        let tiles = diff_frames(&prev, &curr, h, w, c, ts, 2.0).unwrap();
        assert_eq!(tiles.len(), 1);
        assert_eq!(tiles[0].tile_x, 32);
        assert_eq!(tiles[0].tile_y, 48);
        assert!(tiles[0].rms_diff > 2.0);
        let total_tiles = (h / ts) * (w / ts);
        assert_eq!(total_tiles, 64);
    }

    #[test]
    fn avx2_matches_scalar_row_ssd() {
        let a: Vec<u8> = (0..137).map(|i| ((i * 37) % 256) as u8).collect();
        let b: Vec<u8> = (0..137).map(|i| ((i * 53 + 11) % 256) as u8).collect();
        let scalar = row_ssd_scalar(&a, &b);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            let avx = unsafe { row_ssd_avx2(&a, &b) };
            assert_eq!(scalar, avx);
        }
    }
}
