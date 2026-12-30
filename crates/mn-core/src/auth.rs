//! Cryptographic integrity & authentication envelopes for MNBC bytecode and MNMF models (VXN-075).
//!
//! Zero external dependencies, pure safe Rust:
//! - FIPS 180-4 SHA-256 content identity.
//! - RFC 2104 HMAC-SHA256 authentication with constant-time tag comparison.
//! - Format-version, artifact-kind, metadata, epoch, and nonce binding (`MNSG` envelope v1).
//! - Bounded `ReplayGuard` rejecting replayed or stale-epoch envelopes.
//! - Never treats CRC-32 as cryptographic authenticity.

use crate::engine::machine::Executable;
use crate::model_format::{self, Model};
use std::collections::BTreeSet;

pub const ENVELOPE_MAGIC: &[u8; 4] = b"MNSG";
pub const ENVELOPE_VERSION: u16 = 1;
pub const KIND_MNBC: u8 = 1;
pub const KIND_MNMF: u8 = 2;
pub const MAX_METADATA_BYTES: usize = 16 * 1024;
pub const DEFAULT_MAX_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuthError {
    Truncated,
    BadMagic,
    UnsupportedVersion(u16),
    WrongKind { expected: u8, actual: u8 },
    WrongFormatVersion { expected: u32, actual: u32 },
    OversizedPayload { len: usize, max: usize },
    InvalidMetadata(&'static str),
    MetadataMismatch,
    DigestMismatch,
    MacInvalid,
    StaleEpoch { min_epoch: u64, actual: u64 },
    ReplayDetected,
    DecodeError(String),
}

impl std::fmt::Display for AuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for AuthError {}

// ---------------------------------------------------------------------------
// FIPS 180-4 SHA-256 (zero-dep pure safe Rust)
// ---------------------------------------------------------------------------

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256(data: &[u8]) -> [u8; 32] {
    sha256_slices(&[data])
}

pub fn sha256_slices(parts: &[&[u8]]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let total_len: usize = parts.iter().map(|p| p.len()).sum();
    let bit_len = (total_len as u64).wrapping_mul(8);
    let mut buf = Vec::with_capacity(total_len + 72);
    for p in parts {
        buf.extend_from_slice(p);
    }
    buf.push(0x80);
    while (buf.len() % 64) != 56 {
        buf.push(0);
    }
    buf.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in buf.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, slot) in w.iter_mut().enumerate().take(16) {
            let b = &chunk[i * 4..i * 4 + 4];
            *slot = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K256[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut block = [0u8; 64];
    if key.len() > 64 {
        let kh = sha256(key);
        block[..32].copy_from_slice(&kh);
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= block[i];
        opad[i] ^= block[i];
    }
    let inner = sha256_slices(&[&ipad, data]);
    sha256_slices(&[&opad, &inner])
}

pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// ---------------------------------------------------------------------------
// Authenticated Envelope (`MNSG`) + Replay Guard
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ReplayGuard {
    min_epoch: u64,
    max_entries: usize,
    seen: BTreeSet<(u64, [u8; 16])>,
}

impl ReplayGuard {
    pub fn new(min_epoch: u64, max_entries: usize) -> Self {
        Self {
            min_epoch,
            max_entries: max_entries.max(1),
            seen: BTreeSet::new(),
        }
    }

    pub fn check_and_record(&mut self, epoch: u64, nonce: [u8; 16]) -> Result<(), AuthError> {
        if epoch < self.min_epoch {
            return Err(AuthError::StaleEpoch {
                min_epoch: self.min_epoch,
                actual: epoch,
            });
        }
        if self.seen.contains(&(epoch, nonce)) {
            return Err(AuthError::ReplayDetected);
        }
        if self.seen.len() >= self.max_entries {
            if let Some(oldest) = self.seen.iter().next().copied() {
                self.seen.remove(&oldest);
            }
        }
        self.seen.insert((epoch, nonce));
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedEnvelope<'a> {
    pub kind: u8,
    pub format_version: u32,
    pub metadata: String,
    pub epoch: u64,
    pub nonce: [u8; 16],
    pub digest: [u8; 32],
    pub payload: &'a [u8],
}

/// Seal payload into an authenticated `MNSG` binary envelope binding header, metadata,
/// epoch, nonce, SHA-256 content identity, and HMAC-SHA256 authentication tag.
pub fn seal_envelope(
    kind: u8,
    format_version: u32,
    metadata: &str,
    epoch: u64,
    nonce: [u8; 16],
    payload: &[u8],
    key: &[u8],
) -> Result<Vec<u8>, AuthError> {
    if metadata.len() > MAX_METADATA_BYTES {
        return Err(AuthError::InvalidMetadata("metadata exceeds cap"));
    }
    let digest = sha256(payload);
    let mut out = Vec::with_capacity(64 + metadata.len() + payload.len() + 64);
    out.extend_from_slice(ENVELOPE_MAGIC);
    out.extend_from_slice(&ENVELOPE_VERSION.to_le_bytes());
    out.push(kind);
    out.extend_from_slice(&format_version.to_le_bytes());
    out.extend_from_slice(&(metadata.len() as u32).to_le_bytes());
    out.extend_from_slice(metadata.as_bytes());
    out.extend_from_slice(&epoch.to_le_bytes());
    out.extend_from_slice(&nonce);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&digest);
    out.extend_from_slice(payload);
    let tag = hmac_sha256(key, &out);
    out.extend_from_slice(&tag);
    Ok(out)
}

/// Verify an `MNSG` envelope before any payload decoding occurs.
pub fn open_envelope<'a>(
    bytes: &'a [u8],
    key: &[u8],
    expected_kind: u8,
    expected_format_version: Option<u32>,
    expected_metadata: Option<&str>,
    max_payload_bytes: usize,
    replay_guard: Option<&mut ReplayGuard>,
) -> Result<VerifiedEnvelope<'a>, AuthError> {
    const MIN_LEN: usize = 4 + 2 + 1 + 4 + 4 + 8 + 16 + 8 + 32 + 32;
    if bytes.len() < MIN_LEN {
        return Err(AuthError::Truncated);
    }
    let (body, tag_bytes) = bytes.split_at(bytes.len() - 32);
    let expected_tag = hmac_sha256(key, body);
    if !constant_time_eq(&expected_tag, tag_bytes) {
        return Err(AuthError::MacInvalid);
    }
    let mut pos = 0usize;
    let take = |b: &'a [u8], p: &mut usize, n: usize| -> Result<&'a [u8], AuthError> {
        let end = p.checked_add(n).ok_or(AuthError::Truncated)?;
        if end > b.len() {
            return Err(AuthError::Truncated);
        }
        let s = &b[*p..end];
        *p = end;
        Ok(s)
    };
    if take(body, &mut pos, 4)? != ENVELOPE_MAGIC {
        return Err(AuthError::BadMagic);
    }
    let ver = u16::from_le_bytes(take(body, &mut pos, 2)?.try_into().unwrap());
    if ver != ENVELOPE_VERSION {
        return Err(AuthError::UnsupportedVersion(ver));
    }
    let kind = take(body, &mut pos, 1)?[0];
    if kind != expected_kind {
        return Err(AuthError::WrongKind {
            expected: expected_kind,
            actual: kind,
        });
    }
    let format_version = u32::from_le_bytes(take(body, &mut pos, 4)?.try_into().unwrap());
    if let Some(exp_fv) = expected_format_version {
        if format_version != exp_fv {
            return Err(AuthError::WrongFormatVersion {
                expected: exp_fv,
                actual: format_version,
            });
        }
    }
    let meta_len = u32::from_le_bytes(take(body, &mut pos, 4)?.try_into().unwrap()) as usize;
    if meta_len > MAX_METADATA_BYTES {
        return Err(AuthError::InvalidMetadata("metadata exceeds cap"));
    }
    let meta_bytes = take(body, &mut pos, meta_len)?;
    let metadata = std::str::from_utf8(meta_bytes)
        .map_err(|_| AuthError::InvalidMetadata("metadata not UTF-8"))?
        .to_owned();
    if let Some(exp_meta) = expected_metadata {
        if metadata != exp_meta {
            return Err(AuthError::MetadataMismatch);
        }
    }
    let epoch = u64::from_le_bytes(take(body, &mut pos, 8)?.try_into().unwrap());
    let nonce: [u8; 16] = take(body, &mut pos, 16)?.try_into().unwrap();
    let payload_len_u64 = u64::from_le_bytes(take(body, &mut pos, 8)?.try_into().unwrap());
    let payload_len =
        usize::try_from(payload_len_u64).map_err(|_| AuthError::OversizedPayload {
            len: usize::MAX,
            max: max_payload_bytes,
        })?;
    if payload_len > max_payload_bytes {
        return Err(AuthError::OversizedPayload {
            len: payload_len,
            max: max_payload_bytes,
        });
    }
    let digest: [u8; 32] = take(body, &mut pos, 32)?.try_into().unwrap();
    let payload = take(body, &mut pos, payload_len)?;
    if pos != body.len() {
        return Err(AuthError::Truncated);
    }
    let actual_digest = sha256(payload);
    if !constant_time_eq(&digest, &actual_digest) {
        return Err(AuthError::DigestMismatch);
    }
    if let Some(guard) = replay_guard {
        guard.check_and_record(epoch, nonce)?;
    }
    Ok(VerifiedEnvelope {
        kind,
        format_version,
        metadata,
        epoch,
        nonce,
        digest,
        payload,
    })
}

pub fn seal_mnbc(
    mnbc_bytes: &[u8],
    format_version: u32,
    metadata: &str,
    epoch: u64,
    nonce: [u8; 16],
    key: &[u8],
) -> Result<Vec<u8>, AuthError> {
    seal_envelope(
        KIND_MNBC,
        format_version,
        metadata,
        epoch,
        nonce,
        mnbc_bytes,
        key,
    )
}

pub fn verify_and_decode_mnbc(
    envelope: &[u8],
    key: &[u8],
    expected_metadata: Option<&str>,
    max_bytes: usize,
    replay_guard: Option<&mut ReplayGuard>,
) -> Result<Executable, AuthError> {
    let env = open_envelope(
        envelope,
        key,
        KIND_MNBC,
        None,
        expected_metadata,
        max_bytes,
        replay_guard,
    )?;
    Executable::decode(env.payload).map_err(|e| AuthError::DecodeError(e.detail))
}

pub fn seal_mnmf(
    mnmf_bytes: &[u8],
    metadata: &str,
    epoch: u64,
    nonce: [u8; 16],
    key: &[u8],
) -> Result<Vec<u8>, AuthError> {
    seal_envelope(
        KIND_MNMF,
        model_format::FORMAT_VERSION,
        metadata,
        epoch,
        nonce,
        mnmf_bytes,
        key,
    )
}

pub fn verify_and_read_mnmf(
    envelope: &[u8],
    key: &[u8],
    allowed_architectures: &[&str],
    max_bytes: usize,
    replay_guard: Option<&mut ReplayGuard>,
) -> Result<Model, AuthError> {
    let env = open_envelope(
        envelope,
        key,
        KIND_MNMF,
        Some(model_format::FORMAT_VERSION),
        None,
        max_bytes,
        replay_guard,
    )?;
    model_format::read_model_bounded(env.payload, allowed_architectures, max_bytes)
        .map_err(|e| AuthError::DecodeError(e.to_string()))
}
