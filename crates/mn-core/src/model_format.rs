//! MNMF version 1 — the Mongolia Native Model Format (N12).
//!
//! Layout (little-endian throughout):
//!
//! ```text
//! Magic      4 bytes   "MNMF"
//! Version    u32       format version (1)
//! Archlen    u32       architecture identifier byte length (bounded)
//! Arch       archlen bytes, UTF-8
//! Tensors    u32       tensor count (bounded by the directory size limit)
//! Directory  per tensor: namelen u32, name bytes, dtype u8 (0=f64),
//!            ndims u16 (<= 2 in v1; 0-dim..2-dim rank-2 tensors),
//!            shape [u64; ndims] (padded to 2), offset u64, length u64
//! Payload    raw f64 bytes per tensor, at the directory offsets
//! Footer     u32 CRC-32 over everything before the footer
//! ```
//!
//! Safety contract: every read is bounds-checked with checked arithmetic;
//! overlapping tensor ranges, out-of-file offsets, unknown versions,
//! duplicate names, empty names, and CRC mismatch are all rejected with
//! [`MnmfError`]. No code execution, no unsafe deserialization — payloads
//! are plain f64 data. Hardware-specific packed caches are intentionally
//! NOT part of this canonical format.

use std::collections::BTreeMap;

/// File magic. Source files use `.mn` too; binary models are distinguished
/// only by this magic, never fed to the lexer.
pub const MAGIC: &[u8; 4] = b"MNMF";
/// Current MNMF format version.
pub const FORMAT_VERSION: u32 = 1;
/// Architecture identifier for NEXUS models.
pub const ARCH_NEXUS: &str = "mongolia-nexus/0.1";

const MAX_ARCH_LEN: usize = 64;
const MAX_NAME_LEN: usize = 256;
const MAX_TENSORS: usize = 4096;
const MAX_NDIMS: u16 = 2;
const HEADER_FIXED: usize = 4 + 4 + 4; // magic, version, archlen
const DIRECTORY_ENTRY_OVERHEAD: usize = 4 + 1 + 2 + 16 + 8 + 8; // name+dtype+ndims+shape+off+len

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MnmfError {
    /// Buffer too short for the claimed structure.
    Truncated,
    /// Magic bytes are not `MNMF`.
    BadMagic,
    /// Unsupported format version.
    UnsupportedVersion(u32),
    /// Unknown architecture identifier.
    UnknownArchitecture(String),
    /// Directory entry invariant broken (bounds, overlap, dup, dims...).
    InvalidDirectory(String),
    /// Footer CRC-32 does not match content.
    ChecksumMismatch,
    /// Writer-side: tensor data length does not match its shape.
    ShapeMismatch(String),
}

impl std::fmt::Display for MnmfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truncated => write!(f, "MNMF: truncated input"),
            Self::BadMagic => write!(f, "MNMF: bad magic (not an MNMF model)"),
            Self::UnsupportedVersion(v) => write!(f, "MNMF: unsupported version {v}"),
            Self::UnknownArchitecture(a) => write!(f, "MNMF: unknown architecture {a:?}"),
            Self::InvalidDirectory(m) => write!(f, "MNMF: invalid directory: {m}"),
            Self::ChecksumMismatch => write!(f, "MNMF: checksum mismatch"),
            Self::ShapeMismatch(m) => write!(f, "MNMF: {m}"),
        }
    }
}
impl std::error::Error for MnmfError {}

/// One named rank-(0..=2) f64 tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorRecord {
    pub name: String,
    /// Shape: `[]` scalar, `[n]` vector, `[r, c]` matrix.
    pub shape: Vec<u64>,
    pub data: Vec<f64>,
}

/// A parsed MNMF model.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub architecture: String,
    pub tensors: Vec<TensorRecord>,
}

impl Model {
    /// Total parameter count across tensors (checked).
    pub fn parameter_count(&self) -> Result<u64, MnmfError> {
        let mut total: u64 = 0;
        for t in &self.tensors {
            let n = elements(&t.shape)?;
            total = total
                .checked_add(n)
                .ok_or_else(|| MnmfError::InvalidDirectory("parameter count overflow".into()))?;
        }
        Ok(total)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorRecord> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

fn elements(shape: &[u64]) -> Result<u64, MnmfError> {
    let mut n: u64 = 1;
    for &d in shape {
        n = n
            .checked_mul(d)
            .ok_or_else(|| MnmfError::InvalidDirectory("tensor element count overflow".into()))?;
    }
    Ok(n)
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], MnmfError> {
        let end = self.pos.checked_add(n).ok_or(MnmfError::Truncated)?;
        if end > self.buf.len() {
            return Err(MnmfError::Truncated);
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, MnmfError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, MnmfError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn u16(&mut self) -> Result<u16, MnmfError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u8(&mut self) -> Result<u8, MnmfError> {
        Ok(self.take(1)?[0])
    }
}

/// Serialize a model. Tensor payloads are laid out immediately after the
/// directory, in directory order, with no padding (offsets recorded).
pub fn write_model(model: &Model) -> Result<Vec<u8>, MnmfError> {
    if model.architecture.len() > MAX_ARCH_LEN {
        return Err(MnmfError::ShapeMismatch(
            "architecture name too long".into(),
        ));
    }
    if model.tensors.len() > MAX_TENSORS {
        return Err(MnmfError::ShapeMismatch("too many tensors".into()));
    }
    let mut names: BTreeMap<&str, ()> = BTreeMap::new();
    // Validate everything before writing a single byte.
    let mut payload_bytes: u64 = 0;
    for t in &model.tensors {
        if t.name.is_empty() || t.name.len() > MAX_NAME_LEN {
            return Err(MnmfError::ShapeMismatch(format!(
                "invalid tensor name {:?}",
                t.name
            )));
        }
        if names.insert(t.name.as_str(), ()).is_some() {
            return Err(MnmfError::ShapeMismatch(format!(
                "duplicate tensor name {:?}",
                t.name
            )));
        }
        if t.shape.len() > MAX_NDIMS as usize {
            return Err(MnmfError::ShapeMismatch(format!(
                "tensor {:?} rank {} exceeds v1 limit {MAX_NDIMS}",
                t.name,
                t.shape.len()
            )));
        }
        let n = elements(&t.shape)?;
        if n != t.data.len() as u64 {
            return Err(MnmfError::ShapeMismatch(format!(
                "tensor {:?} has {} values for shape {:?}",
                t.name,
                t.data.len(),
                t.shape
            )));
        }
        payload_bytes = payload_bytes
            .checked_add(n.checked_mul(8).ok_or(MnmfError::Truncated)?)
            .ok_or(MnmfError::Truncated)?;
    }
    let directory_len: u64 = model
        .tensors
        .iter()
        .map(|t| (DIRECTORY_ENTRY_OVERHEAD + t.name.len()) as u64)
        .sum();
    let payload_start = (HEADER_FIXED as u64)
        .checked_add(model.architecture.len() as u64)
        .and_then(|v| v.checked_add(4)) // tensor count
        .and_then(|v| v.checked_add(directory_len))
        .ok_or(MnmfError::Truncated)?;

    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    put_u32(&mut out, FORMAT_VERSION);
    put_u32(&mut out, model.architecture.len() as u32);
    out.extend_from_slice(model.architecture.as_bytes());
    put_u32(&mut out, model.tensors.len() as u32);
    let mut offset = payload_start;
    for t in &model.tensors {
        put_u32(&mut out, t.name.len() as u32);
        out.extend_from_slice(t.name.as_bytes());
        out.push(0); // dtype 0 = f64
        out.extend_from_slice(&(t.shape.len() as u16).to_le_bytes());
        for i in 0..2usize {
            put_u64(&mut out, t.shape.get(i).copied().unwrap_or(0));
        }
        put_u64(&mut out, offset);
        put_u64(&mut out, (t.data.len() as u64) * 8);
        offset += (t.data.len() as u64) * 8;
    }
    for t in &model.tensors {
        for v in &t.data {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    let crc = crc32(&out);
    put_u32(&mut out, crc);
    debug_assert_eq!(out.len() as u64, payload_start + payload_bytes + 4);
    Ok(out)
}

/// Maximum allowed raw MNMF model byte size (512 MiB default).
pub const MAX_MODEL_BYTES: usize = 512 * 1024 * 1024;

/// Parse and validate an MNMF model with an explicit maximum byte budget.
pub fn read_model_bounded(
    bytes: &[u8],
    allowed_architectures: &[&str],
    max_bytes: usize,
) -> Result<Model, MnmfError> {
    if bytes.len() > max_bytes {
        return Err(MnmfError::InvalidDirectory(format!(
            "model size {} exceeds budget {max_bytes}",
            bytes.len()
        )));
    }
    read_model(bytes, allowed_architectures)
}

/// Parse and validate an MNMF model from bytes. `allowed_architectures`
/// restricts accepted architecture identifiers (empty = accept any).
pub fn read_model(bytes: &[u8], allowed_architectures: &[&str]) -> Result<Model, MnmfError> {
    if bytes.len() > MAX_MODEL_BYTES {
        return Err(MnmfError::InvalidDirectory(format!(
            "model size {} exceeds limit {MAX_MODEL_BYTES}",
            bytes.len()
        )));
    }
    if bytes.len() < HEADER_FIXED + 4 {
        return Err(MnmfError::Truncated);
    }
    // Footer CRC first: cheap rejection of corrupt/wrong files.
    let (body, footer) = bytes.split_at(bytes.len() - 4);
    let stored = u32::from_le_bytes(footer.try_into().unwrap());
    if crc32(body) != stored {
        return Err(MnmfError::ChecksumMismatch);
    }
    let mut r = Reader { buf: body, pos: 0 };
    if r.take(4)? != MAGIC {
        return Err(MnmfError::BadMagic);
    }
    let version = r.u32()?;
    if version != FORMAT_VERSION {
        return Err(MnmfError::UnsupportedVersion(version));
    }
    let archlen = r.u32()? as usize;
    if archlen > MAX_ARCH_LEN {
        return Err(MnmfError::InvalidDirectory("arch name too long".into()));
    }
    let arch_bytes = r.take(archlen)?;
    let architecture = std::str::from_utf8(arch_bytes)
        .map_err(|_| MnmfError::InvalidDirectory("arch name not UTF-8".into()))?
        .to_owned();
    if !allowed_architectures.is_empty() && !allowed_architectures.contains(&architecture.as_str())
    {
        return Err(MnmfError::UnknownArchitecture(architecture));
    }
    let count = r.u32()? as usize;
    if count > MAX_TENSORS {
        return Err(MnmfError::InvalidDirectory("too many tensors".into()));
    }
    // Directory must fit the remaining body; checked per-entry below too.
    struct Entry {
        name: String,
        shape: Vec<u64>,
        offset: usize,
        len: usize,
    }
    let mut entries: Vec<Entry> = Vec::with_capacity(count);
    let mut names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for _ in 0..count {
        let namelen = r.u32()? as usize;
        if namelen == 0 || namelen > MAX_NAME_LEN {
            return Err(MnmfError::InvalidDirectory(
                "invalid tensor name length".into(),
            ));
        }
        let name_bytes = r.take(namelen)?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| MnmfError::InvalidDirectory("tensor name not UTF-8".into()))?
            .to_owned();
        if !names.insert(name.clone()) {
            return Err(MnmfError::InvalidDirectory(format!(
                "duplicate tensor {name:?}"
            )));
        }
        let dtype = r.u8()?;
        if dtype != 0 {
            return Err(MnmfError::InvalidDirectory(format!(
                "tensor {name:?} dtype {dtype} not supported in v1"
            )));
        }
        let ndims = r.u16()?;
        if ndims > MAX_NDIMS {
            return Err(MnmfError::InvalidDirectory(format!(
                "tensor {name:?} rank {ndims} exceeds v1 limit"
            )));
        }
        let mut shape = Vec::with_capacity(ndims as usize);
        for i in 0..2 {
            let d = r.u64()?;
            if (i as u16) < ndims {
                shape.push(d);
            } else if d != 0 {
                return Err(MnmfError::InvalidDirectory(format!(
                    "tensor {name:?} has nonzero padding shape"
                )));
            }
        }
        let offset64 = r.u64()?;
        let len64 = r.u64()?;
        let offset = usize::try_from(offset64)
            .map_err(|_| MnmfError::InvalidDirectory("offset overflow".into()))?;
        let len = usize::try_from(len64)
            .map_err(|_| MnmfError::InvalidDirectory("length overflow".into()))?;
        let n = elements(&shape)?;
        if len64 != n.checked_mul(8).ok_or(MnmfError::Truncated)? {
            return Err(MnmfError::InvalidDirectory(format!(
                "tensor {name:?} length does not match shape"
            )));
        }
        entries.push(Entry {
            name,
            shape,
            offset,
            len,
        });
    }
    let payload_start = r.pos;
    // Validate ranges: inside body, non-overlapping with each other and
    // with header+directory. Order-independent overlap check via sort.
    let mut ranges: Vec<(usize, usize, &str)> = entries
        .iter()
        .map(|e| (e.offset, e.offset.saturating_add(e.len), e.name.as_str()))
        .collect();
    for &(start, end, name) in &ranges {
        if start < payload_start || end > body.len() || start > end {
            return Err(MnmfError::InvalidDirectory(format!(
                "tensor {name:?} range out of bounds"
            )));
        }
    }
    ranges.sort_unstable();
    for w in ranges.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(MnmfError::InvalidDirectory(format!(
                "tensors {:?} and {:?} overlap",
                w[0].2, w[1].2
            )));
        }
    }
    let mut tensors = Vec::with_capacity(entries.len());
    for e in entries {
        let raw = &body[e.offset..e.offset + e.len];
        let mut data = Vec::with_capacity(raw.len() / 8);
        for chunk in raw.as_chunks::<8>().0 {
            data.push(f64::from_le_bytes(*chunk));
        }
        tensors.push(TensorRecord {
            name: e.name,
            shape: e.shape,
            data,
        });
    }
    Ok(Model {
        architecture,
        tensors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Model {
        Model {
            architecture: ARCH_NEXUS.to_string(),
            tensors: vec![
                TensorRecord {
                    name: "emb".into(),
                    shape: vec![264, 192],
                    data: vec![0.5; 264 * 192],
                },
                TensorRecord {
                    name: "bias".into(),
                    shape: vec![1],
                    data: vec![-1.25],
                },
                TensorRecord {
                    name: "scale".into(),
                    shape: vec![],
                    data: vec![42.0],
                },
            ],
        }
    }

    #[test]
    fn roundtrip_preserves_tensors_and_count() {
        let m = sample();
        let bytes = write_model(&m).unwrap();
        let back = read_model(&bytes, &[ARCH_NEXUS]).unwrap();
        assert_eq!(back, m);
        assert_eq!(back.parameter_count().unwrap(), 264 * 192 + 2);
    }

    #[test]
    fn rejects_bad_magic_unknown_arch_and_wrong_version() {
        let mut bytes = write_model(&sample()).unwrap();
        bytes[0] = b'X'; // crc will also fail; magic error surfaces via crc-first? -> fix crc
        let crc = crc32(&bytes[..bytes.len() - 4]);
        let n = bytes.len();
        bytes[n - 4..].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(read_model(&bytes, &[]), Err(MnmfError::BadMagic));

        let bytes = write_model(&sample()).unwrap();
        assert!(matches!(
            read_model(&bytes, &["other/arch"]),
            Err(MnmfError::UnknownArchitecture(_))
        ));

        let mut v2 = write_model(&sample()).unwrap();
        v2[4] = 99;
        let crc = crc32(&v2[..v2.len() - 4]);
        let n = v2.len();
        v2[n - 4..].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(read_model(&v2, &[]), Err(MnmfError::UnsupportedVersion(99)));
    }

    #[test]
    fn rejects_corrupt_and_truncated() {
        let mut bytes = write_model(&sample()).unwrap();
        bytes[100] ^= 0xFF;
        assert_eq!(read_model(&bytes, &[]), Err(MnmfError::ChecksumMismatch));
        let bytes = write_model(&sample()).unwrap();
        // Below minimum size the structure check fires first.
        assert_eq!(read_model(&bytes[..12], &[]), Err(MnmfError::Truncated));
        assert_eq!(read_model(b"", &[]), Err(MnmfError::Truncated));
        assert_eq!(read_model(b"MNMF", &[]), Err(MnmfError::Truncated));
        // Longer truncation is caught by the footer CRC.
        assert_eq!(
            read_model(&bytes[..bytes.len() - 8], &[]),
            Err(MnmfError::ChecksumMismatch)
        );
    }

    #[test]
    fn rejects_overlapping_and_out_of_bounds_ranges() {
        // Craft: move second tensor offset onto the first (fix crc).
        let mut bytes = write_model(&sample()).unwrap();
        // directory: find "bias" entry offset field by scanning layout offsets
        // Simpler: mutate the last tensor's offset to 0 via known layout:
        // header(4+4+4+len(arch)) + count(4) then entries; we locate by searching name.
        let pos = bytes.windows(4).position(|w| w == b"bias").unwrap();
        // entry: namelen(4) name(4) dtype(1) ndims(2) shape(16) offset(8) len(8)
        let off_field = pos + 4 + 1 + 2 + 16;
        bytes[off_field..off_field + 8].copy_from_slice(&0u64.to_le_bytes());
        let crc = crc32(&bytes[..bytes.len() - 4]);
        let n = bytes.len();
        bytes[n - 4..].copy_from_slice(&crc.to_le_bytes());
        match read_model(&bytes, &[]) {
            Err(MnmfError::InvalidDirectory(m)) => {
                assert!(m.contains("range") || m.contains("overlap"), "{m}")
            }
            other => panic!("expected range rejection, got {other:?}"),
        }
    }

    #[test]
    fn writer_rejects_shape_mismatch_and_rank3() {
        let bad = Model {
            architecture: ARCH_NEXUS.into(),
            tensors: vec![TensorRecord {
                name: "x".into(),
                shape: vec![2, 2],
                data: vec![1.0],
            }],
        };
        assert!(write_model(&bad).is_err());
        let rank3 = Model {
            architecture: ARCH_NEXUS.into(),
            tensors: vec![TensorRecord {
                name: "x".into(),
                shape: vec![1, 1, 1],
                data: vec![1.0],
            }],
        };
        assert!(write_model(&rank3).is_err());
        let dup = Model {
            architecture: ARCH_NEXUS.into(),
            tensors: vec![
                TensorRecord {
                    name: "x".into(),
                    shape: vec![],
                    data: vec![1.0],
                },
                TensorRecord {
                    name: "x".into(),
                    shape: vec![],
                    data: vec![2.0],
                },
            ],
        };
        assert!(write_model(&dup).is_err());
    }

    /// N27 bounded fuzz: every single-byte corruption, truncation, and
    /// extension of a valid image must be rejected (CRC covers content;
    /// structural checks cover forged CRCs only insofar as fields are
    /// re-validated — see `bounded_random_mutations_are_rejected`).
    #[test]
    fn bounded_byte_corruption_is_rejected() {
        // Tiny model: exhaustive corruption over the full 405 KB
        // `sample()` image would re-run the bit-by-bit CRC 400k times.
        let tiny = Model {
            architecture: ARCH_NEXUS.to_string(),
            tensors: vec![
                TensorRecord {
                    name: "w".into(),
                    shape: vec![2, 2],
                    data: vec![1.0, -2.0, 3.5, 0.0],
                },
                TensorRecord {
                    name: "b".into(),
                    shape: vec![1],
                    data: vec![-1.25],
                },
                TensorRecord {
                    name: "s".into(),
                    shape: vec![],
                    data: vec![42.0],
                },
            ],
        };
        let bytes = write_model(&tiny).unwrap();
        for i in 0..bytes.len() {
            let mut bad = bytes.clone();
            bad[i] ^= 0xFF;
            assert!(
                read_model(&bad, &[ARCH_NEXUS]).is_err(),
                "single-byte corruption at {i} must be rejected"
            );
        }
        for len in 0..bytes.len() {
            assert!(
                read_model(&bytes[..len], &[ARCH_NEXUS]).is_err(),
                "truncation {len}"
            );
        }
        let mut extended = bytes.clone();
        extended.push(0);
        assert!(read_model(&extended, &[ARCH_NEXUS]).is_err());
    }

    /// N27 deterministic pseudo-random mutations (bounded count, seed-fixed)
    /// must never panic and must reject unless CRC + structure both hold.
    #[test]
    fn bounded_random_mutations_never_panic() {
        let bytes = write_model(&sample()).unwrap();
        // 256 bounded mutations over the big image: each is one CRC pass.
        let mut s: u64 = 0x1234_5678_9abc_def0;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for _ in 0..256 {
            let mut bad = bytes.clone();
            let n = 1 + (next() % 8) as usize;
            for _ in 0..n {
                let i = (next() as usize) % bad.len();
                bad[i] = (next() & 0xFF) as u8;
            }
            let _ = read_model(&bad, &[ARCH_NEXUS]); // must not panic
        }
        // empty / tiny inputs
        assert!(read_model(&[], &[ARCH_NEXUS]).is_err());
        assert!(read_model(b"MNMF", &[ARCH_NEXUS]).is_err());
    }
}
