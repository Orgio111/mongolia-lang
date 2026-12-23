//! Binary `.oslot` container format for memory-mapped SyncSlot corpora.
//!
//! Layout (all little-endian):
//! - Header (24 bytes):
//!   - magic:      [u8; 4] = b"OSLT"
//!   - version:    u16     = 1
//!   - slot_size:  u16     = 12
//!   - num_slots:  u64
//!   - meta_offset:u64     = 24 + num_slots * 12 * 2
//! - Slot tensor:  [num_slots, 12] u16
//! - Metadata:     [num_slots] SlotMeta (8 bytes each)

use crate::syncslot::SLOT_SIZE;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

pub const OSLT_MAGIC: &[u8; 4] = b"OSLT";
pub const OSLT_VERSION: u16 = 1;
pub const HEADER_SIZE: usize = 24;
pub const META_SIZE: usize = 8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotMeta {
    pub modality_id: u8,
    pub flags: u8,
    pub spatial_x: i16,
    pub spatial_y: i16,
    pub delta_t_ms: u16,
}

impl SlotMeta {
    pub fn to_le_bytes(self) -> [u8; META_SIZE] {
        let mut b = [0u8; META_SIZE];
        b[0] = self.modality_id;
        b[1] = self.flags;
        b[2..4].copy_from_slice(&self.spatial_x.to_le_bytes());
        b[4..6].copy_from_slice(&self.spatial_y.to_le_bytes());
        b[6..8].copy_from_slice(&self.delta_t_ms.to_le_bytes());
        b
    }

    pub fn from_le_bytes(b: [u8; META_SIZE]) -> Self {
        Self {
            modality_id: b[0],
            flags: b[1],
            spatial_x: i16::from_le_bytes([b[2], b[3]]),
            spatial_y: i16::from_le_bytes([b[4], b[5]]),
            delta_t_ms: u16::from_le_bytes([b[6], b[7]]),
        }
    }
}

pub fn write_oslot(path: &Path, slots: &[[u16; SLOT_SIZE]], meta: &[SlotMeta]) -> io::Result<()> {
    if !meta.is_empty() && meta.len() != slots.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "meta length must be 0 or match slots length",
        ));
    }
    let num_slots = slots.len() as u64;
    let slot_bytes = num_slots
        .checked_mul((SLOT_SIZE * 2) as u64)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "slot byte size overflow"))?;
    let meta_offset = (HEADER_SIZE as u64)
        .checked_add(slot_bytes)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "meta offset overflow"))?;

    let mut f = File::create(path)?;
    f.write_all(OSLT_MAGIC)?;
    f.write_all(&OSLT_VERSION.to_le_bytes())?;
    f.write_all(&(SLOT_SIZE as u16).to_le_bytes())?;
    f.write_all(&num_slots.to_le_bytes())?;
    f.write_all(&meta_offset.to_le_bytes())?;

    let mut slot_buf = Vec::with_capacity(slots.len() * SLOT_SIZE * 2);
    for slot in slots {
        for &tok in slot {
            slot_buf.extend_from_slice(&tok.to_le_bytes());
        }
    }
    f.write_all(&slot_buf)?;

    if meta.is_empty() {
        let zeros = [0u8; META_SIZE];
        for _ in 0..slots.len() {
            f.write_all(&zeros)?;
        }
    } else {
        let mut meta_buf = Vec::with_capacity(meta.len() * META_SIZE);
        for m in meta {
            meta_buf.extend_from_slice(&m.to_le_bytes());
        }
        f.write_all(&meta_buf)?;
    }
    Ok(())
}

pub fn read_oslot(path: &Path) -> io::Result<(Vec<[u16; SLOT_SIZE]>, Vec<SlotMeta>)> {
    let mut f = File::open(path)?;
    let mut hdr = [0u8; HEADER_SIZE];
    f.read_exact(&mut hdr)?;
    if &hdr[0..4] != OSLT_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid OSLT magic",
        ));
    }
    let version = u16::from_le_bytes([hdr[4], hdr[5]]);
    let slot_size = u16::from_le_bytes([hdr[6], hdr[7]]);
    if version != OSLT_VERSION || slot_size as usize != SLOT_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported OSLT version or slot_size",
        ));
    }
    let num_slots = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
    let mut slot_bytes = vec![0u8; num_slots * SLOT_SIZE * 2];
    f.read_exact(&mut slot_bytes)?;

    let mut slots = Vec::with_capacity(num_slots);
    for chunk in slot_bytes.as_chunks::<{ SLOT_SIZE * 2 }>().0 {
        let mut s = [0u16; SLOT_SIZE];
        for (i, dst) in s.iter_mut().enumerate() {
            *dst = u16::from_le_bytes([chunk[i * 2], chunk[i * 2 + 1]]);
        }
        slots.push(s);
    }

    let mut meta_bytes = vec![0u8; num_slots * META_SIZE];
    f.read_exact(&mut meta_bytes)?;
    let mut meta = Vec::with_capacity(num_slots);
    for &chunk in meta_bytes.as_chunks::<META_SIZE>().0 {
        meta.push(SlotMeta::from_le_bytes(chunk));
    }
    Ok((slots, meta))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::syncslot::{decode_slots, encode_syncslot};

    #[test]
    fn oslot_roundtrip() {
        let input = "Сайн байна уу OMNI-PEB! fn test() { return 42; }".as_bytes();
        let slots = encode_syncslot(input);
        let meta: Vec<SlotMeta> = (0..slots.len())
            .map(|i| SlotMeta {
                modality_id: 0,
                flags: 1,
                spatial_x: i as i16,
                spatial_y: 0,
                delta_t_ms: 20,
            })
            .collect();
        let path = std::env::temp_dir().join("omni_test_roundtrip.oslot");
        write_oslot(&path, &slots, &meta).unwrap();
        let (r_slots, r_meta) = read_oslot(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(r_slots, slots);
        assert_eq!(r_meta, meta);
        assert_eq!(decode_slots(&r_slots), input);
    }
}
