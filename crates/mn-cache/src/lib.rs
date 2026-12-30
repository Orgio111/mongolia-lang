#![forbid(unsafe_code)]
//! Unison-style content-addressed cache keyed by canonical HIR SHA-256.

pub mod ed25519;
pub mod hash;
pub mod sha256;
pub mod store;

pub use ed25519::{sha512_bytes, SigningKey, VerifyingKey};
pub use hash::hir_content_hash;
pub use sha256::{sha256_bytes, sha256_hex};
pub use store::{CacheStatus, CacheStore};
