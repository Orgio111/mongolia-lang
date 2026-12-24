//! FastCDC (Gear Rolling Hash) + UTF-8 Safe SyncSlot tokenizer-free chunker.
//!
//! Hard invariants:
//! - Slot width M = 12 bytes max.
//! - Vocabulary V = 258 (0..=255 raw bytes, 256 = <EOC>, 257 = <PAD>).
//! - Valid UTF-8 multibyte characters (Cyrillic 0xD0/0xD1, 3-4 byte emoji/CJK)
//!   are never split across slot boundaries.
//! - Arbitrary raw binary bytes (0..=255) never fail and round-trip 100% losslessly.
//! - AVX2 and scalar code paths produce bit-for-bit identical output.

pub const SLOT_SIZE: usize = 12;
pub const EOC_TOKEN: u16 = 256;
pub const PAD_TOKEN: u16 = 257;
pub const VOCAB_SIZE: usize = 258;
pub const CDC_MASK: u64 = 0x7;
pub const MIN_CDC_LEN: usize = 4;

const GEAR_SEED: u64 = 0x4F4D_4E49_5045_4231;

/// Deterministic SplitMix64 Gear rolling hash table (256 entries).
pub const GEAR_TABLE: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut state = GEAR_SEED;
    let mut i = 0;
    while i < 256 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        table[i] = z ^ (z >> 31);
        i += 1;
    }
    table
};

#[inline]
pub fn is_whitespace(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\r' | b'\t')
}

#[inline]
pub fn is_code_delim(b: u8) -> bool {
    matches!(
        b,
        b'(' | b')'
            | b'['
            | b']'
            | b'{'
            | b'}'
            | b';'
            | b','
            | b'.'
            | b':'
            | b'='
            | b'+'
            | b'-'
            | b'*'
            | b'/'
            | b'<'
            | b'>'
            | b'!'
            | b'&'
            | b'|'
            | b'@'
            | b'#'
    )
}

#[inline]
fn is_two_byte_op(a: u8, b: u8) -> bool {
    matches!(
        (a, b),
        (b'-', b'>') | (b'=', b'=') | (b'!', b'=') | (b'<', b'=') | (b'>', b'=') | (b':', b':')
    )
}

/// Returns the byte length (1..=4) of a valid UTF-8 codepoint starting at `idx`.
/// Invalid/truncated byte sequences return 1 so raw binary streams round-trip safely.
#[inline]
pub fn utf8_step(data: &[u8], idx: usize) -> usize {
    let b0 = data[idx];
    if b0 < 0x80 {
        return 1;
    }
    let rem = data.len() - idx;
    if (0xC2..=0xDF).contains(&b0) && rem >= 2 {
        let b1 = data[idx + 1];
        if (0x80..=0xBF).contains(&b1) {
            return 2;
        }
    } else if (0xE0..=0xEF).contains(&b0) && rem >= 3 {
        let b1 = data[idx + 1];
        let b2 = data[idx + 2];
        if (0x80..=0xBF).contains(&b1) && (0x80..=0xBF).contains(&b2) {
            let valid_b1 = match b0 {
                0xE0 => b1 >= 0xA0,
                0xED => b1 <= 0x9F, // exclude UTF-16 surrogates
                _ => true,
            };
            if valid_b1 {
                return 3;
            }
        }
    } else if (0xF0..=0xF4).contains(&b0) && rem >= 4 {
        let b1 = data[idx + 1];
        let b2 = data[idx + 2];
        let b3 = data[idx + 3];
        if (0x80..=0xBF).contains(&b1) && (0x80..=0xBF).contains(&b2) && (0x80..=0xBF).contains(&b3)
        {
            let valid_b1 = match b0 {
                0xF0 => b1 >= 0x90,
                0xF4 => b1 <= 0x8F,
                _ => true,
            };
            if valid_b1 {
                return 4;
            }
        }
    }
    1
}

#[inline]
fn pack_slot(chunk: &[u8]) -> [u16; SLOT_SIZE] {
    let mut slot = [PAD_TOKEN; SLOT_SIZE];
    let n = chunk.len().min(SLOT_SIZE);
    for (dst, &src) in slot.iter_mut().zip(chunk.iter().take(n)) {
        *dst = src as u16;
    }
    if n < SLOT_SIZE {
        slot[n] = EOC_TOKEN;
    }
    slot
}

#[inline]
fn next_slot_end_scalar(data: &[u8], start: usize) -> usize {
    let len = data.len();
    let max_end = (start + SLOT_SIZE).min(len);
    let mut i = start;
    let mut h: u64 = 0;

    while i < max_end {
        let step = utf8_step(data, i);
        if i + step > max_end {
            break;
        }
        if step == 1 {
            let b = data[i];
            if is_whitespace(b) {
                if i > start {
                    return i + 1;
                }
                if b == b'\n' || b == b'\r' {
                    return start + 1;
                }
                let mut end = start + 1;
                let ws_cap = (start + 4).min(max_end);
                while end < ws_cap && data[end] == b {
                    end += 1;
                }
                return end;
            }
            if is_code_delim(b) {
                if i > start {
                    return i;
                }
                if start + 2 <= max_end && is_two_byte_op(b, data[start + 1]) {
                    return start + 2;
                }
                return start + 1;
            }
        }
        for &byte in &data[i..i + step] {
            h = (h << 1).wrapping_add(GEAR_TABLE[byte as usize]);
        }
        i += step;
        if (i - start) >= MIN_CDC_LEN && (h & CDC_MASK) == 0 {
            return i;
        }
    }
    if i == start && start < len {
        // Unreachable for SLOT_SIZE >= 4, kept as defensive safety.
        start + 1
    } else {
        i
    }
}

/// Scalar SyncSlot encoder (reference path, 100% identical to AVX2 path).
pub fn encode_syncslot_scalar(data: &[u8]) -> Vec<[u16; SLOT_SIZE]> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut slots = Vec::with_capacity(data.len() / 6 + 1);
    let mut start = 0;
    while start < data.len() {
        let end = next_slot_end_scalar(data, start);
        slots.push(pack_slot(&data[start..end]));
        start = end;
    }
    slots
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn classify_window_avx2(ptr: *const u8) -> (u32, u32, u32) {
    use std::arch::x86_64::*;

    let v = _mm256_loadu_si256(ptr as *const __m256i);
    let non_ascii = _mm256_movemask_epi8(v) as u32;
    if (non_ascii & 0x0FFF) != 0 {
        return (0, 0, non_ascii);
    }

    let mut ws = _mm256_cmpeq_epi8(v, _mm256_set1_epi8(b' ' as i8));
    ws = _mm256_or_si256(ws, _mm256_cmpeq_epi8(v, _mm256_set1_epi8(b'\n' as i8)));
    ws = _mm256_or_si256(ws, _mm256_cmpeq_epi8(v, _mm256_set1_epi8(b'\r' as i8)));
    ws = _mm256_or_si256(ws, _mm256_cmpeq_epi8(v, _mm256_set1_epi8(b'\t' as i8)));
    let ws_mask = _mm256_movemask_epi8(ws) as u32;

    // Split ASCII bytes into low nibble (0..15) and high nibble (0..7) for O(1) pshufb lookup.
    // Delimiters in 0x20..0x7F:
    //   0x21(!) 0x23(#) 0x26(&) 0x28(() 0x29()) 0x2A(*) 0x2B(+) 0x2C(,) 0x2D(-) 0x2E(.) 0x2F(/)
    //   0x3A(:) 0x3B(;) 0x3C(<) 0x3D(=) 0x3E(>)
    //   0x40(@)
    //   0x5B([) 0x5D(])
    //   0x7B({) 0x7C(|) 0x7D(})
    let lo_lut = _mm256_setr_epi8(
        0x04, 0x01, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x01, 0x03, 0x1B, 0x13, 0x1B, 0x03,
        0x01, 0x04, 0x01, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x01, 0x03, 0x1B, 0x13, 0x1B,
        0x03, 0x01,
    );
    let hi_lut = _mm256_setr_epi8(
        0x00, 0x00, 0x01, 0x02, 0x04, 0x08, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x01, 0x02, 0x04, 0x08, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00,
    );
    let lo_nib = _mm256_and_si256(v, _mm256_set1_epi8(0x0F));
    let hi_nib = _mm256_and_si256(_mm256_srli_epi16(v, 4), _mm256_set1_epi8(0x0F));
    let hit = _mm256_and_si256(
        _mm256_shuffle_epi8(lo_lut, lo_nib),
        _mm256_shuffle_epi8(hi_lut, hi_nib),
    );
    let cd = _mm256_xor_si256(
        _mm256_cmpeq_epi8(hit, _mm256_setzero_si256()),
        _mm256_set1_epi8(-1),
    );
    let cd_mask = _mm256_movemask_epi8(cd) as u32;

    (ws_mask, cd_mask, non_ascii)
}

/// AVX2-accelerated SyncSlot encoder (falls back to scalar on tails or non-x86).
pub fn encode_syncslot_avx2(data: &[u8]) -> Vec<[u16; SLOT_SIZE]> {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { encode_syncslot_avx2_inner(data) };
        }
    }
    encode_syncslot_scalar(data)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn encode_syncslot_avx2_inner(data: &[u8]) -> Vec<[u16; SLOT_SIZE]> {
    let len = data.len();
    if len == 0 {
        return Vec::new();
    }
    let mut slots = Vec::with_capacity(len / 6 + 1);
    let mut start = 0usize;
    let mut win_base = usize::MAX;
    let mut ws_mask = 0u32;
    let mut cd_mask = 0u32;
    let mut non_ascii_mask = 0u32;
    let mut masks_valid = false;

    while start < len {
        // Refresh 32-byte SIMD classification window when remaining bytes allow.
        if start + 32 <= len {
            if win_base == usize::MAX || start - win_base >= 20 {
                win_base = start;
                let (w, c, n) = classify_window_avx2(data.as_ptr().add(win_base));
                ws_mask = w;
                cd_mask = c;
                non_ascii_mask = n;
                masks_valid = (n & 0x0FFF) == 0;
            }
            let rel = start - win_base;
            let local_na = non_ascii_mask >> rel;
            if (local_na & 0x0FFF) == 0 && !masks_valid {
                win_base = start;
                let (w, c, n) = classify_window_avx2(data.as_ptr().add(win_base));
                ws_mask = w;
                cd_mask = c;
                non_ascii_mask = n;
                masks_valid = (n & 0x0FFF) == 0;
            }
            let rel = start - win_base;
            let local_na = non_ascii_mask >> rel;
            // Fast-path only when the next 12 bytes are pure ASCII and masks are valid.
            if (local_na & 0x0FFF) == 0 && masks_valid {
                let local_ws = ws_mask >> rel;
                let local_cd = cd_mask >> rel;
                let any_delim = (local_ws | local_cd) & 0x0FFF;
                let max_end = start + SLOT_SIZE;
                let mut i = start;
                let mut h: u64 = 0;
                let mut end = max_end;
                while i < max_end {
                    let bit = 1u32 << (i - start);
                    if (any_delim & bit) != 0 {
                        let b = *data.get_unchecked(i);
                        if (local_ws & bit) != 0 {
                            if i > start {
                                end = i + 1;
                                break;
                            }
                            if b == b'\n' || b == b'\r' {
                                end = start + 1;
                                break;
                            }
                            let mut e = start + 1;
                            let ws_cap = start + 4;
                            while e < ws_cap && *data.get_unchecked(e) == b {
                                e += 1;
                            }
                            end = e;
                            break;
                        } else {
                            if i > start {
                                end = i;
                                break;
                            }
                            if is_two_byte_op(b, *data.get_unchecked(start + 1)) {
                                end = start + 2;
                            } else {
                                end = start + 1;
                            }
                            break;
                        }
                    }
                    let b = *data.get_unchecked(i);
                    h = (h << 1).wrapping_add(GEAR_TABLE[b as usize]);
                    i += 1;
                    if (i - start) >= MIN_CDC_LEN && (h & CDC_MASK) == 0 {
                        end = i;
                        break;
                    }
                }
                slots.push(pack_slot(&data[start..end]));
                start = end;
                continue;
            }
        }
        let end = next_slot_end_scalar(data, start);
        slots.push(pack_slot(&data[start..end]));
        start = end;
    }
    slots
}

/// Default dispatcher: uses AVX2 when available on x86_64, else scalar.
pub fn encode_syncslot(data: &[u8]) -> Vec<[u16; SLOT_SIZE]> {
    encode_syncslot_avx2(data)
}

/// Fixed-size MegaByte baseline patcher (M = 12 bytes per slot).
pub fn encode_fixed_patch(data: &[u8]) -> Vec<[u16; SLOT_SIZE]> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut slots = Vec::with_capacity(data.len().div_ceil(SLOT_SIZE));
    for chunk in data.chunks(SLOT_SIZE) {
        slots.push(pack_slot(chunk));
    }
    slots
}

/// 100% lossless SyncSlot/FixedPatch decoder back to raw bytes.
pub fn decode_slots(slots: &[[u16; SLOT_SIZE]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slots.len() * 8);
    for slot in slots {
        for &tok in slot {
            if tok >= EOC_TOKEN {
                break;
            }
            out.push(tok as u8);
        }
    }
    out
}

/// Verify that no valid multibyte UTF-8 sequence from `original` was split across slots.
pub fn check_utf8_integrity(slots: &[[u16; SLOT_SIZE]]) -> bool {
    for slot in slots {
        let mut bytes = Vec::with_capacity(SLOT_SIZE);
        for &tok in slot {
            if tok >= EOC_TOKEN {
                break;
            }
            bytes.push(tok as u8);
        }
        if std::str::from_utf8(&bytes).is_err() {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_avx2_scalar_parity_multilingual() {
        let samples: &[&[u8]] = &[
            b"",
            b"a",
            b"Hello, OMNI-PEB! Tokenizer-free AI 1234567890.",
            "Сайн байна уу, дэлхий! Монгол кирилл бичгийн слот хуваалтын тест 2026.".as_bytes(),
            "функц бодох(жин: Тензор<бодит64, [2, 2]>) -> бодит64 { буцаах 1.0; }".as_bytes(),
            "🚀🔥🧠🇲🇳✨ Emoji + Монгол + Rust fn main() { println!(\"hi\"); }".as_bytes(),
            &[
                0x00, 0xFF, 0xD0, 0xD1, 0x80, 0xC2, 0x00, 0xFE, 0xF0, 0x9F, 0x9A, 0x80, 0xAA,
            ],
        ];
        for &sample in samples {
            let s_scalar = encode_syncslot_scalar(sample);
            let s_avx2 = encode_syncslot_avx2(sample);
            assert_eq!(s_scalar, s_avx2, "AVX2 and scalar must match bit-for-bit");
            assert_eq!(decode_slots(&s_scalar), sample);
            assert_eq!(decode_slots(&encode_fixed_patch(sample)), sample);
            if std::str::from_utf8(sample).is_ok() {
                assert!(check_utf8_integrity(&s_scalar));
            }
        }
    }

    #[test]
    fn shift_invariance_resyncs() {
        let body =
            b"abcdefghijklmnopqrstuvwxyz0123456789_alpha_beta_gamma_delta_epsilon_omega_1234567890";
        let mut prefixed = b"XX ".to_vec();
        prefixed.extend_from_slice(body);
        let a = encode_syncslot(body);
        let b = encode_syncslot(&prefixed);
        let mut matches = 0usize;
        for slot in &a {
            if b.contains(slot) {
                matches += 1;
            }
        }
        assert!(
            matches >= a.len() / 2,
            "Expected CDC resync, matched {matches}/{}",
            a.len()
        );
    }
}
