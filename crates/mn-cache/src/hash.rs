//! Script-independent content addressing over canonical typed HIR.
use crate::sha256::sha256_hex;
use mn_core::engine::CheckedProgram;

/// Computes a deterministic SHA-256 hex key from `CheckedProgram::hir_dump()`.
/// Because Mongolian Cyrillic and English keywords lower to identical HIR,
/// translated source files map to the exact same content hash.
pub fn hir_content_hash(checked: &CheckedProgram<'_>) -> String {
    let dump = checked.hir_dump();
    let mut buf = Vec::with_capacity(dump.len() + 16);
    buf.extend_from_slice(b"mn-hir-v1\n");
    buf.extend_from_slice(dump.as_bytes());
    sha256_hex(&buf)
}
