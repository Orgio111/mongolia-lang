//! Atomic content-addressed disk store for verified MNBC bytecode artifacts.
use crate::sha256::sha256_bytes;
use mn_core::engine::machine::Executable;
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug)]
pub struct CacheStatus {
    pub dir: PathBuf,
    pub entries: usize,
    pub total_bytes: u64,
}

pub struct CacheStore {
    root: PathBuf,
    objects: PathBuf,
}

fn is_valid_hex_key(key: &str) -> bool {
    key.len() == 64 && key.bytes().all(|b| b.is_ascii_hexdigit())
}

impl CacheStore {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, String> {
        let root = dir.as_ref().to_path_buf();
        let objects = root.join("objects");
        fs::create_dir_all(&objects).map_err(|e| format!("failed to create cache dir: {e}"))?;
        Ok(Self { root, objects })
    }

    pub fn object_path(&self, key: &str) -> Result<PathBuf, String> {
        if !is_valid_hex_key(key) {
            return Err("invalid SHA-256 cache key".into());
        }
        Ok(self.objects.join(key))
    }

    /// Reads an artifact only if its payload SHA-256 matches AND `Executable::decode` succeeds.
    pub fn get(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
        let path = self.object_path(key)?;
        let raw = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("cache read error: {e}")),
        };
        if raw.len() < 32 {
            return Err("corrupted cache entry (truncated header)".into());
        }
        let (stored_digest, payload) = raw.split_at(32);
        let actual_digest = sha256_bytes(payload);
        if stored_digest != actual_digest {
            return Err("cache integrity check failed (SHA-256 mismatch)".into());
        }
        Executable::decode(payload)
            .map_err(|e| format!("cached MNBC failed verification: {}: {}", e.code, e.detail))?;
        Ok(Some(payload.to_vec()))
    }

    /// Stores verified MNBC bytes atomically under `objects/<key>` prefixed with payload SHA-256.
    pub fn put(&self, key: &str, mnbc_bytes: &[u8]) -> Result<(), String> {
        let path = self.object_path(key)?;
        Executable::decode(mnbc_bytes)
            .map_err(|e| format!("refusing to cache invalid MNBC: {}: {}", e.code, e.detail))?;
        let digest = sha256_bytes(mnbc_bytes);
        let tmp = self
            .objects
            .join(format!("{key}.{}.tmp", std::process::id()));
        {
            let mut f =
                fs::File::create(&tmp).map_err(|e| format!("cache temp create failed: {e}"))?;
            f.write_all(&digest)
                .and_then(|_| f.write_all(mnbc_bytes))
                .and_then(|_| f.sync_all())
                .map_err(|e| format!("cache write failed: {e}"))?;
        }
        fs::rename(&tmp, &path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("cache atomic rename failed: {e}")
        })?;
        Ok(())
    }

    pub fn status(&self) -> Result<CacheStatus, String> {
        let mut entries = 0usize;
        let mut total_bytes = 0u64;
        for entry in fs::read_dir(&self.objects).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let meta = entry.metadata().map_err(|e| e.to_string())?;
            if meta.is_file() {
                entries += 1;
                total_bytes = total_bytes.saturating_add(meta.len());
            }
        }
        Ok(CacheStatus {
            dir: self.root.clone(),
            entries,
            total_bytes,
        })
    }

    pub fn clear(&self) -> Result<usize, String> {
        let mut removed = 0usize;
        for entry in fs::read_dir(&self.objects).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            if path.is_file() {
                fs::remove_file(path).map_err(|e| e.to_string())?;
                removed += 1;
            }
        }
        Ok(removed)
    }
}
