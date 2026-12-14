//! N11 streaming byte dataset engine (bounded, deterministic).
//!
//! Reads raw byte shards (the tokenizer-free model's native input),
//! computes a CRC-32 checksum, deduplicates exact documents, splits
//! train/validation/test deterministically from a seed, and exposes a
//! resumable cursor. Everything is bounded by explicit limits; failures are
//! `Err(String)` with a reason, never panics.
#![allow(dead_code)]
use std::fs;
use std::path::Path;

/// Hard bounds. These match the spirit of the existing CSV limits: small
/// enough to hold in memory on the target laptop, large enough for smoke
/// and Nano-scale experiments on byte shards.
pub const MAX_BYTES: usize = 16 * 1024 * 1024; // 16 MiB per load
pub const MAX_DOCUMENTS: usize = 4096;
pub const MAX_DOCUMENT_BYTES: usize = 1024 * 1024;

/// (train, validation, test) document indices.
pub type SplitIndices = (Vec<usize>, Vec<usize>, Vec<usize>);

/// CRC-32 (IEEE, reflected) — same polynomial as the checkpoint wire format.
pub fn crc32(data: &[u8]) -> u32 {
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

/// Extract a document from one JSONL line: either a bare JSON string or an
/// object whose `"text"` field is a string. Returns the document bytes.
fn extract_json_text(line: &str, lineno: usize) -> Result<Vec<u8>, String> {
    let b = line.as_bytes();
    if b.first() == Some(&b'"') {
        let (s, end) = parse_json_string(line, 0, lineno)?;
        if end != b.len() {
            return Err(format!("line {lineno}: trailing data after JSON string"));
        }
        return Ok(s.into_bytes());
    }
    if b.first() == Some(&b'{') {
        let mut i = 1;
        loop {
            i = skip_ws(b, i);
            if b.get(i) == Some(&b'}') {
                return Err(format!("line {lineno}: object has no \"text\" field"));
            }
            if b.get(i) != Some(&b'"') {
                return Err(format!("line {lineno}: expected object key"));
            }
            let (key, next) = parse_json_string(line, i, lineno)?;
            i = skip_ws(b, next);
            if b.get(i) != Some(&b':') {
                return Err(format!("line {lineno}: expected ':' after key"));
            }
            i = skip_ws(b, i + 1);
            if key == "text" {
                if b.get(i) != Some(&b'"') {
                    return Err(format!("line {lineno}: \"text\" must be a string"));
                }
                let (s, _) = parse_json_string(line, i, lineno)?;
                return Ok(s.into_bytes());
            }
            // skip one JSON value (string / number / literal / nested)
            i = skip_json_value(line, i, lineno)?;
            i = skip_ws(b, i);
            if b.get(i) == Some(&b',') {
                i += 1;
                continue;
            }
            if b.get(i) == Some(&b'}') {
                return Err(format!("line {lineno}: object has no \"text\" field"));
            }
            return Err(format!("line {lineno}: expected ',' or '}}'"));
        }
    }
    Err(format!("line {lineno}: expected JSON string or object"))
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t') {
        i += 1;
    }
    i
}

/// Skip one JSON value starting at `i`; returns the index just past it.
fn skip_json_value(line: &str, i: usize, lineno: usize) -> Result<usize, String> {
    let b = line.as_bytes();
    match b.get(i) {
        Some(b'"') => parse_json_string(line, i, lineno).map(|(_, end)| end),
        Some(b'{') => {
            let mut depth = 0usize;
            let mut j = i;
            while j < b.len() {
                match b[j] {
                    b'"' => {
                        j = parse_json_string(line, j, lineno)?.1;
                        continue;
                    }
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            return Ok(j + 1);
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
            Err(format!("line {lineno}: unterminated object"))
        }
        Some(b'[') => {
            let mut depth = 0usize;
            let mut j = i;
            while j < b.len() {
                match b[j] {
                    b'"' => {
                        j = parse_json_string(line, j, lineno)?.1;
                        continue;
                    }
                    b'[' => depth += 1,
                    b']' => {
                        depth -= 1;
                        if depth == 0 {
                            return Ok(j + 1);
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
            Err(format!("line {lineno}: unterminated array"))
        }
        Some(b't') if line[i..].starts_with("true") => Ok(i + 4),
        Some(b'f') if line[i..].starts_with("false") => Ok(i + 5),
        Some(b'n') if line[i..].starts_with("null") => Ok(i + 4),
        Some(c) if c.is_ascii_digit() || *c == b'-' => {
            let mut j = i;
            while j < b.len() && matches!(b[j], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                j += 1;
            }
            Ok(j)
        }
        _ => Err(format!("line {lineno}: invalid JSON value")),
    }
}

/// Parse a JSON string starting at byte `start` (must point at `"`).
/// Returns the decoded text and the byte index just past the closing quote.
fn parse_json_string(line: &str, start: usize, lineno: usize) -> Result<(String, usize), String> {
    let b = line.as_bytes();
    if b.get(start) != Some(&b'"') {
        return Err(format!("line {lineno}: expected string"));
    }
    let mut out = String::new();
    let mut i = start + 1;
    while i < b.len() {
        match b[i] {
            b'"' => return Ok((out, i + 1)),
            b'\\' => {
                i += 1;
                match b.get(i) {
                    Some(b'"') => out.push('"'),
                    Some(b'\\') => out.push('\\'),
                    Some(b'/') => out.push('/'),
                    Some(b'b') => out.push('\u{0008}'),
                    Some(b'f') => out.push('\u{000C}'),
                    Some(b'n') => out.push('\n'),
                    Some(b'r') => out.push('\r'),
                    Some(b't') => out.push('\t'),
                    Some(b'u') => {
                        let hex = line
                            .get(i + 1..i + 5)
                            .ok_or_else(|| format!("line {lineno}: bad \\u escape"))?;
                        let mut cp = u32::from_str_radix(hex, 16)
                            .map_err(|_| format!("line {lineno}: bad \\u escape"))?;
                        i += 4;
                        if (0xD800..0xDC00).contains(&cp) {
                            // high surrogate: expect a following low surrogate
                            if b.get(i + 1) == Some(&b'\\') && b.get(i + 2) == Some(&b'u') {
                                let hex2 = line
                                    .get(i + 3..i + 7)
                                    .ok_or_else(|| format!("line {lineno}: bad surrogate pair"))?;
                                let lo = u32::from_str_radix(hex2, 16)
                                    .map_err(|_| format!("line {lineno}: bad surrogate pair"))?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return Err(format!("line {lineno}: bad surrogate pair"));
                                }
                                cp = 0x1_0000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                i += 6;
                            } else {
                                return Err(format!("line {lineno}: unpaired surrogate"));
                            }
                        } else if (0xDC00..0xE000).contains(&cp) {
                            return Err(format!("line {lineno}: unpaired surrogate"));
                        }
                        out.push(
                            char::from_u32(cp)
                                .ok_or_else(|| format!("line {lineno}: bad \\u escape"))?,
                        );
                    }
                    _ => return Err(format!("line {lineno}: invalid escape")),
                }
                i += 1;
            }
            c if c < 0x20 => {
                return Err(format!("line {lineno}: control character in string"));
            }
            _ => {
                // copy one UTF-8 char verbatim
                let ch_len = utf8_len(b[i]);
                let end = i + ch_len;
                let chunk = line
                    .get(i..end)
                    .ok_or_else(|| format!("line {lineno}: invalid UTF-8"))?;
                out.push_str(chunk);
                i = end;
            }
        }
    }
    Err(format!("line {lineno}: unterminated string"))
}

fn utf8_len(first: u8) -> usize {
    if first < 0x80 {
        1
    } else if first >= 0xF0 {
        4
    } else if first >= 0xE0 {
        3
    } else {
        2
    }
}

/// xorshift64* — deterministic PRNG for shuffling/splitting.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in `0..n`.
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        (self.next_u64() % n as u64) as usize
    }
    /// Fisher–Yates shuffle in place.
    pub fn shuffle<T>(&mut self, xs: &mut [T]) {
        for i in (1..xs.len()).rev() {
            let j = self.below(i + 1);
            xs.swap(i, j);
        }
    }
}

/// A loaded set of byte documents with provenance bookkeeping.
#[derive(Debug, Clone)]
pub struct ByteDataset {
    /// Documents in corpus order (after dedup at load time).
    pub documents: Vec<Vec<u8>>,
    /// CRC-32 of the concatenated unique document bytes (content hash).
    pub checksum: u32,
    /// Number of exact-duplicate documents dropped at load time.
    pub duplicates_dropped: usize,
}

impl ByteDataset {
    /// Load JSONL from `path`: one document per line, each line either a JSON
    /// string or an object with a `"text"` string field. Bounded by the same
    /// limits as [`Self::load`]; malformed lines are errors, never panics.
    pub fn load_jsonl(path: &Path) -> Result<Self, String> {
        let meta = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if !meta.is_file() {
            return Err(format!("{}: expected a regular file", path.display()));
        }
        if meta.len() > MAX_BYTES as u64 {
            return Err(format!(
                "{}: exceeds {MAX_BYTES}-byte load limit",
                path.display()
            ));
        }
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if bytes.len() > MAX_BYTES {
            return Err("input exceeds the load limit".into());
        }
        Self::from_jsonl_bytes(&bytes)
    }

    /// Build a dataset from JSONL bytes held in memory.
    pub fn from_jsonl_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_BYTES {
            return Err(format!("input exceeds {MAX_BYTES}-byte limit"));
        }
        let mut raw_docs: Vec<Vec<u8>> = Vec::new();
        for (i, raw_line) in bytes.split(|b| *b == b'\n').enumerate() {
            let line = std::str::from_utf8(raw_line)
                .map_err(|e| format!("line {}: invalid UTF-8 ({e})", i + 1))?;
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            raw_docs.push(extract_json_text(line, i + 1)?);
        }
        if raw_docs.len() > MAX_DOCUMENTS {
            return Err(format!("exceeds {MAX_DOCUMENTS}-document limit"));
        }
        let mut documents: Vec<Vec<u8>> = Vec::new();
        let mut dropped = 0usize;
        for doc in raw_docs {
            if doc.len() > MAX_DOCUMENT_BYTES {
                return Err(format!("document exceeds {MAX_DOCUMENT_BYTES}-byte limit"));
            }
            if documents.contains(&doc) {
                dropped += 1;
                continue;
            }
            documents.push(doc);
        }
        if documents.is_empty() {
            return Err("no documents in input".into());
        }
        let mut checksum = 0u32;
        for doc in &documents {
            checksum = checksum.wrapping_add(crc32(doc));
        }
        Ok(Self {
            documents,
            checksum,
            duplicates_dropped: dropped,
        })
    }

    /// Load raw bytes from `path`. If `separator` is `Some(b)`, documents are
    /// split on that byte (empty documents are dropped); otherwise the whole
    /// file is one document. Exact duplicates are dropped keeping first
    /// occurrence order. Bounded by [`MAX_BYTES`]/[`MAX_DOCUMENTS`]/
    /// [`MAX_DOCUMENT_BYTES`].
    pub fn load(path: &Path, separator: Option<u8>) -> Result<Self, String> {
        let meta = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if !meta.is_file() {
            return Err(format!("{}: expected a regular file", path.display()));
        }
        if meta.len() > MAX_BYTES as u64 {
            return Err(format!(
                "{}: exceeds {MAX_BYTES}-byte load limit",
                path.display()
            ));
        }
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if bytes.len() > MAX_BYTES {
            return Err("input exceeds the load limit".into());
        }
        Self::from_bytes(&bytes, separator)
    }

    /// Build a dataset in memory (tests, embeddings, synthetic corpora).
    pub fn from_bytes(bytes: &[u8], separator: Option<u8>) -> Result<Self, String> {
        if bytes.len() > MAX_BYTES {
            return Err(format!("input exceeds {MAX_BYTES}-byte limit"));
        }
        let mut raw_docs: Vec<&[u8]> = Vec::new();
        match separator {
            Some(sep) => {
                for doc in bytes.split(|b| *b == sep) {
                    if doc.is_empty() {
                        continue;
                    }
                    raw_docs.push(doc);
                }
            }
            None => {
                if !bytes.is_empty() {
                    raw_docs.push(bytes);
                }
            }
        }
        if raw_docs.len() > MAX_DOCUMENTS {
            return Err(format!("exceeds {MAX_DOCUMENTS}-document limit"));
        }
        let mut documents: Vec<Vec<u8>> = Vec::new();
        let mut dropped = 0usize;
        for doc in raw_docs {
            if doc.len() > MAX_DOCUMENT_BYTES {
                return Err(format!("document exceeds {MAX_DOCUMENT_BYTES}-byte limit"));
            }
            if documents.contains(&doc.to_vec()) {
                dropped += 1;
                continue;
            }
            documents.push(doc.to_vec());
        }
        if documents.is_empty() {
            return Err("no documents in input".into());
        }
        let mut checksum = 0u32;
        for doc in &documents {
            checksum = checksum.wrapping_add(crc32(doc));
        }
        Ok(Self {
            documents,
            checksum,
            duplicates_dropped: dropped,
        })
    }

    /// Total unique bytes across documents.
    pub fn total_bytes(&self) -> usize {
        self.documents.iter().map(Vec::len).sum()
    }

    /// Deterministic train/val/test split by document index.
    /// `val_percent`/`test_percent` are percentages (0..=100); the split is
    /// computed from a seeded shuffle of document indices, so the same seed
    /// always reproduces the same partition. Returns indices per split.
    pub fn split_indices(
        &self,
        seed: u64,
        val_percent: usize,
        test_percent: usize,
    ) -> Result<SplitIndices, String> {
        if val_percent > 100 || test_percent > 100 || val_percent + test_percent > 100 {
            return Err("split percentages must sum to at most 100".into());
        }
        let n = self.documents.len();
        let mut idx: Vec<usize> = (0..n).collect();
        Rng::new(seed).shuffle(&mut idx);
        let n_test = n * test_percent / 100;
        let n_val = n * val_percent / 100;
        let (test, rest) = idx.split_at(n_test);
        let (val, train) = rest.split_at(n_val);
        Ok((train.to_vec(), val.to_vec(), test.to_vec()))
    }

    /// Cursor into document order for resumable streaming: yields document
    /// indices starting at `start`, wrapping deterministically. The cursor
    /// state is just the next index — persist it in a checkpoint and pass it
    /// back to resume exactly.
    pub fn cursor(&self, start: usize) -> Result<Cursor, String> {
        if self.documents.is_empty() {
            return Err("empty dataset has no cursor".into());
        }
        Ok(Cursor {
            next: start % self.documents.len(),
            len: self.documents.len(),
        })
    }
}

/// Resumable document cursor (see [`ByteDataset::cursor`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cursor {
    next: usize,
    len: usize,
}

impl Cursor {
    /// Current position (persist this to resume).
    pub fn position(&self) -> usize {
        self.next
    }
    /// Advance and return the next document index (wraps at the end).
    pub fn next_index(&mut self) -> usize {
        let i = self.next;
        self.next = (self.next + 1) % self.len.max(1);
        i
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_known_vectors() {
        assert_eq!(crc32(b""), 0);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b"hello world"), 0x0D4A_1185);
    }

    #[test]
    fn load_splits_dedups_and_checksums() {
        let ds = ByteDataset::from_bytes(b"hello\nworld\nhello\n\nend", Some(b'\n')).unwrap();
        assert_eq!(ds.documents.len(), 3);
        assert_eq!(ds.duplicates_dropped, 1);
        assert_eq!(ds.total_bytes(), 13);
        assert_ne!(ds.checksum, 0);
    }

    #[test]
    fn whole_file_is_one_document_without_separator() {
        let ds = ByteDataset::from_bytes(b"abc\x00def", None).unwrap();
        assert_eq!(ds.documents, vec![b"abc\x00def".to_vec()]);
    }

    #[test]
    fn empty_input_is_rejected() {
        assert!(ByteDataset::from_bytes(b"", None).is_err());
        assert!(ByteDataset::from_bytes(b"\n\n", Some(b'\n')).is_err());
    }

    #[test]
    fn split_is_deterministic_and_partitioning() {
        let mut bytes = Vec::new();
        for i in 0..20u8 {
            bytes.push(b'a' + i);
            bytes.push(b'\n');
        }
        let ds = ByteDataset::from_bytes(&bytes, Some(b'\n')).unwrap();
        let (train, val, test) = ds.split_indices(42, 20, 10).unwrap();
        assert_eq!(test.len(), 2);
        assert_eq!(val.len(), 4);
        assert_eq!(train.len(), 14);
        // disjoint and covering
        let mut all: Vec<usize> = train.iter().chain(&val).chain(&test).copied().collect();
        all.sort_unstable();
        assert_eq!(all, (0..20).collect::<Vec<_>>());
        // deterministic
        assert_eq!(
            ds.split_indices(42, 20, 10).unwrap(),
            (train.clone(), val.clone(), test.clone())
        );
        // bad percentages rejected
        assert!(ds.split_indices(42, 60, 50).is_err());
    }

    #[test]
    fn cursor_resumes_and_wraps() {
        let ds = ByteDataset::from_bytes(b"a\nb\nc", Some(b'\n')).unwrap();
        let mut cur = ds.cursor(0).unwrap();
        assert_eq!(cur.next_index(), 0);
        assert_eq!(cur.next_index(), 1);
        let pos = cur.position();
        let mut resumed = ds.cursor(pos).unwrap();
        assert_eq!(resumed.next_index(), 2);
        assert_eq!(resumed.next_index(), 0); // wraps
    }

    #[test]
    fn jsonl_strings_and_text_objects() {
        let input = b"\"hello\"\n{\"text\": \"world\", \"lang\": \"mn\"}\n\"hello\"\n\n";
        let ds = ByteDataset::from_jsonl_bytes(input).unwrap();
        assert_eq!(ds.documents, vec![b"hello".to_vec(), b"world".to_vec()]);
        assert_eq!(ds.duplicates_dropped, 1);
    }

    #[test]
    fn jsonl_escapes_and_unicode() {
        let ds = ByteDataset::from_jsonl_bytes(b"{\"text\": \"a\\nb \\u0041\"}\n").unwrap();
        assert_eq!(ds.documents, vec![b"a\nb A".to_vec()]);
        let ds2 =
            ByteDataset::from_jsonl_bytes("{\"text\": \"\\uD83D\\uDE00\"}\n".as_bytes()).unwrap();
        assert_eq!(ds2.documents, vec!["\u{1F600}".as_bytes().to_vec()]);
    }

    #[test]
    fn jsonl_malformed_lines_are_errors() {
        assert!(ByteDataset::from_jsonl_bytes(b"{\"text\": 42}\n").is_err());
        assert!(ByteDataset::from_jsonl_bytes(b"{\"other\": \"x\"}\n").is_err());
        assert!(ByteDataset::from_jsonl_bytes(b"\"unterminated\n").is_err());
        assert!(ByteDataset::from_jsonl_bytes(b"not json\n").is_err());
        assert!(ByteDataset::from_jsonl_bytes(b"\"bad \\q\"\n").is_err());
        assert!(ByteDataset::from_jsonl_bytes(b"").is_err());
    }

    #[test]
    fn shuffle_is_deterministic() {
        let mut a: Vec<usize> = (0..16).collect();
        let mut b = a.clone();
        Rng::new(7).shuffle(&mut a);
        Rng::new(7).shuffle(&mut b);
        assert_eq!(a, b);
        // still a permutation
        let mut sorted = a.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..16).collect::<Vec<_>>());
    }
}
