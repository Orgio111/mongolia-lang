#![forbid(unsafe_code)]
//! Static & Paged KV Cache supporting GQA, batching, and precision modes
//! (`Fp32`, `Bf16`, per-token symmetric `Int8`).

use mn_gpu::tensor_core::round_bf16;
use std::collections::BTreeMap;

pub const PAGE_TOKENS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPrecision {
    Fp32,
    Bf16,
    Int8,
}

#[derive(Clone, Debug)]
enum StoredVec {
    Fp32(Vec<f32>),
    Bf16(Vec<f32>),
    Int8 { q: Vec<i8>, scale: f32 },
}

impl StoredVec {
    fn encode(x: &[f32], prec: KvPrecision) -> Self {
        match prec {
            KvPrecision::Fp32 => Self::Fp32(x.to_vec()),
            KvPrecision::Bf16 => Self::Bf16(x.iter().map(|&v| round_bf16(v)).collect()),
            KvPrecision::Int8 => {
                let mx = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                let scale = if mx > 0.0 { mx / 127.0 } else { 1.0 };
                let q = x
                    .iter()
                    .map(|&v| (v / scale).round().clamp(-127.0, 127.0) as i8)
                    .collect();
                Self::Int8 { q, scale }
            }
        }
    }

    fn decode(&self) -> Vec<f32> {
        match self {
            Self::Fp32(v) | Self::Bf16(v) => v.clone(),
            Self::Int8 { q, scale } => q.iter().map(|&c| f32::from(c) * *scale).collect(),
        }
    }

    fn byte_len(&self) -> usize {
        match self {
            Self::Fp32(v) => v.len() * 4,
            Self::Bf16(v) => v.len() * 2,
            Self::Int8 { q, .. } => q.len() + 4,
        }
    }
}

struct KvPage {
    keys: Vec<Option<StoredVec>>,
    vals: Vec<Option<StoredVec>>,
}

/// Paged KV Cache with physical page pool and per-(sequence, layer) page tables.
pub struct PagedKvCache {
    pub n_layers: usize,
    pub kv_dim: usize,
    pub page_tokens: usize,
    pub precision: KvPrecision,
    pages: Vec<KvPage>,
    free_pages: Vec<usize>,
    /// `(seq_id, layer_idx) -> list of physical page IDs`
    tables: BTreeMap<(usize, usize), Vec<usize>>,
    seq_lens: BTreeMap<usize, usize>,
}

impl PagedKvCache {
    pub fn new(n_layers: usize, kv_dim: usize, max_pages: usize, precision: KvPrecision) -> Self {
        let mut pages = Vec::with_capacity(max_pages);
        for _ in 0..max_pages {
            pages.push(KvPage {
                keys: vec![None; PAGE_TOKENS],
                vals: vec![None; PAGE_TOKENS],
            });
        }
        let free_pages: Vec<usize> = (0..max_pages).rev().collect();
        Self {
            n_layers,
            kv_dim,
            page_tokens: PAGE_TOKENS,
            precision,
            pages,
            free_pages,
            tables: BTreeMap::new(),
            seq_lens: BTreeMap::new(),
        }
    }

    pub fn append(
        &mut self,
        seq_id: usize,
        layer: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), String> {
        if layer >= self.n_layers || k.len() != self.kv_dim || v.len() != self.kv_dim {
            return Err("PagedKvCache append invalid args".into());
        }
        let logical_page = pos / self.page_tokens;
        let slot = pos % self.page_tokens;
        let table = self.tables.entry((seq_id, layer)).or_default();
        while table.len() <= logical_page {
            let pid = self
                .free_pages
                .pop()
                .ok_or("PagedKvCache out of physical pages")?;
            table.push(pid);
        }
        let pid = table[logical_page];
        self.pages[pid].keys[slot] = Some(StoredVec::encode(k, self.precision));
        self.pages[pid].vals[slot] = Some(StoredVec::encode(v, self.precision));
        let len_entry = self.seq_lens.entry(seq_id).or_insert(0);
        *len_entry = (*len_entry).max(pos + 1);
        Ok(())
    }

    pub fn fetch_all(
        &self,
        seq_id: usize,
        layer: usize,
        up_to_len: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let table = self
            .tables
            .get(&(seq_id, layer))
            .ok_or("missing KV page table")?;
        let mut ks = Vec::with_capacity(up_to_len * self.kv_dim);
        let mut vs = Vec::with_capacity(up_to_len * self.kv_dim);
        for pos in 0..up_to_len {
            let pid = *table.get(pos / self.page_tokens).ok_or("missing KV page")?;
            let slot = pos % self.page_tokens;
            let k = self.pages[pid].keys[slot]
                .as_ref()
                .ok_or("empty KV key slot")?;
            let v = self.pages[pid].vals[slot]
                .as_ref()
                .ok_or("empty KV val slot")?;
            ks.extend_from_slice(&k.decode());
            vs.extend_from_slice(&v.decode());
        }
        Ok((ks, vs))
    }

    pub fn release_seq(&mut self, seq_id: usize) {
        for layer in 0..self.n_layers {
            if let Some(pids) = self.tables.remove(&(seq_id, layer)) {
                for pid in pids {
                    for s in 0..self.page_tokens {
                        self.pages[pid].keys[s] = None;
                        self.pages[pid].vals[s] = None;
                    }
                    self.free_pages.push(pid);
                }
            }
        }
        self.seq_lens.remove(&seq_id);
    }

    pub fn seq_len(&self, seq_id: usize) -> usize {
        self.seq_lens.get(&seq_id).copied().unwrap_or(0)
    }

    pub fn allocated_bytes(&self) -> usize {
        let mut total = 0usize;
        for p in &self.pages {
            for k in p.keys.iter().flatten() {
                total += k.byte_len();
            }
            for v in p.vals.iter().flatten() {
                total += v.byte_len();
            }
        }
        total
    }
}
