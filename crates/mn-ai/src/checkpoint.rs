#![forbid(unsafe_code)]
//! Atomic, versioned, SHA-256-checksummed training checkpointing (`MNCK\x01`).
//! Stores model weights, AdamW `m`/`v` moments, LR scheduler state, RNG state,
//! and step counter. Written via sibling `.tmp` + `sync_all()` + `fs::rename()`.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

const MAGIC: &[u8; 5] = b"MNCK\x01";

#[derive(Clone, Debug, PartialEq)]
pub struct CheckpointState {
    pub step: u64,
    pub rng_state: u64,
    pub lr: f32,
    pub weights: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl CheckpointState {
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&self.step.to_le_bytes());
        buf.extend_from_slice(&self.rng_state.to_le_bytes());
        buf.extend_from_slice(&self.lr.to_le_bytes());
        buf.extend_from_slice(&(self.weights.len() as u64).to_le_bytes());
        for &x in self
            .weights
            .iter()
            .chain(self.m.iter())
            .chain(self.v.iter())
        {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        let digest = mn_cache::sha256::sha256_bytes(&buf);
        buf.extend_from_slice(&digest);
        buf
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 5 + 28 + 32 || !bytes.starts_with(MAGIC) {
            return Err("invalid checkpoint magic or truncated header".into());
        }
        let (body, sig) = bytes.split_at(bytes.len() - 32);
        let actual = mn_cache::sha256::sha256_bytes(body);
        if sig != actual {
            return Err("checkpoint SHA-256 checksum mismatch (corrupted or tampered)".into());
        }
        let step = u64::from_le_bytes(body[5..13].try_into().unwrap());
        let rng_state = u64::from_le_bytes(body[13..21].try_into().unwrap());
        let lr = f32::from_le_bytes(body[21..25].try_into().unwrap());
        let n = u64::from_le_bytes(body[25..33].try_into().unwrap()) as usize;
        let expect_payload = n.checked_mul(12).ok_or("checkpoint size overflow")?;
        if body.len() - 33 != expect_payload {
            return Err("checkpoint tensor payload length mismatch".into());
        }
        let mut off = 33;
        let mut read_vec = || {
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(f32::from_le_bytes(body[off..off + 4].try_into().unwrap()));
                off += 4;
            }
            out
        };
        let weights = read_vec();
        let m = read_vec();
        let v = read_vec();
        Ok(Self {
            step,
            rng_state,
            lr,
            weights,
            m,
            v,
        })
    }

    pub fn save_atomic(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("ckpt mkdir: {e}"))?;
            }
        }
        let data = self.encode();
        let tmp = path.with_extension("ckpt.tmp");
        {
            let mut f = File::create(&tmp).map_err(|e| format!("ckpt tmp create: {e}"))?;
            f.write_all(&data)
                .and_then(|_| f.sync_all())
                .map_err(|e| format!("ckpt write: {e}"))?;
        }
        fs::rename(&tmp, path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("ckpt atomic rename: {e}")
        })?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("ckpt read: {e}"))?;
        Self::decode(&bytes)
    }
}
