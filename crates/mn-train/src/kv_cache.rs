//! KV cache implementations: Contiguous, SlidingWindow, and Paged (block-table)
//! with FP32, BF16, and INT8 storage precision options.

use mn_core::simd;

/// Retained `(position, key_f32, value_f32)` entry from a KV cache layer.
pub type KvLayerItem = (usize, Vec<f32>, Vec<f32>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCacheMode {
    Contiguous,
    SlidingWindow { window: usize },
    Paged { block_size: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPrecision {
    Fp32,
    Bf16,
    Int8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvCacheConfig {
    pub n_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub mode: KvCacheMode,
    pub precision: KvPrecision,
}

#[derive(Clone, Debug)]
enum VecStore {
    Fp32(Vec<f32>),
    Bf16(Vec<u16>),
    Int8 { data: Vec<i8>, scale: f32 },
}

impl VecStore {
    fn from_f32(vals: &[f32], precision: KvPrecision) -> Self {
        match precision {
            KvPrecision::Fp32 => Self::Fp32(vals.to_vec()),
            KvPrecision::Bf16 => Self::Bf16(simd::quantize_bf16(vals)),
            KvPrecision::Int8 => {
                let absmax = vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let scale = if absmax > 0.0 { absmax / 127.0 } else { 1.0 };
                let data = vals
                    .iter()
                    .map(|&v| (v / scale).round().clamp(-127.0, 127.0) as i8)
                    .collect();
                Self::Int8 { data, scale }
            }
        }
    }

    fn to_f32(&self) -> Vec<f32> {
        match self {
            Self::Fp32(v) => v.clone(),
            Self::Bf16(v) => v
                .iter()
                .map(|&b| f32::from_bits(u32::from(b) << 16))
                .collect(),
            Self::Int8 { data, scale } => data.iter().map(|&q| q as f32 * *scale).collect(),
        }
    }

    fn byte_len(&self) -> usize {
        match self {
            Self::Fp32(v) => v.len() * 4,
            Self::Bf16(v) => v.len() * 2,
            Self::Int8 { data, .. } => data.len() + 4,
        }
    }
}

#[derive(Clone, Debug)]
struct KvEntry {
    pos: usize,
    k: VecStore,
    v: VecStore,
}

#[derive(Clone, Debug)]
struct PagedPool {
    block_size: usize,
    /// Physical pages; each page holds up to `block_size` entries.
    pages: Vec<Vec<Option<KvEntry>>>,
    /// Logical page index -> physical page index.
    block_table: Vec<usize>,
    len: usize,
}

impl PagedPool {
    fn new(block_size: usize) -> Result<Self, String> {
        if block_size == 0 {
            return Err("paged KV cache block_size must be > 0".into());
        }
        Ok(Self {
            block_size,
            pages: Vec::new(),
            block_table: Vec::new(),
            len: 0,
        })
    }

    fn push(&mut self, entry: KvEntry) {
        let logical_page = entry.pos / self.block_size;
        let slot = entry.pos % self.block_size;
        while self.block_table.len() <= logical_page {
            let phys = self.pages.len();
            self.pages.push(vec![None; self.block_size]);
            self.block_table.push(phys);
        }
        let phys = self.block_table[logical_page];
        self.pages[phys][slot] = Some(entry);
        self.len = self.len.max(pos_plus_one(&self.pages[phys][slot]));
    }

    fn iter_entries(&self) -> Vec<(usize, Vec<f32>, Vec<f32>)> {
        let mut out = Vec::with_capacity(self.len);
        for &phys in &self.block_table {
            for entry in self.pages[phys].iter().flatten() {
                out.push((entry.pos, entry.k.to_f32(), entry.v.to_f32()));
            }
        }
        out
    }

    fn byte_len(&self) -> usize {
        let mut bytes = self.block_table.len() * std::mem::size_of::<usize>();
        for page in &self.pages {
            for entry in page.iter().flatten() {
                bytes += entry.k.byte_len() + entry.v.byte_len();
            }
        }
        bytes
    }

    fn physical_pages(&self) -> usize {
        self.pages.len()
    }
}

fn pos_plus_one(slot: &Option<KvEntry>) -> usize {
    slot.as_ref().map_or(0, |e| e.pos + 1)
}

#[derive(Clone, Debug)]
enum LayerCache {
    Linear(Vec<KvEntry>),
    Paged(PagedPool),
}

/// Multi-layer key/value cache supporting contiguous, sliding-window, and paged storage.
#[derive(Clone, Debug)]
pub struct KvCache {
    cfg: KvCacheConfig,
    layers: Vec<LayerCache>,
}

impl KvCache {
    pub fn new(cfg: KvCacheConfig) -> Result<Self, String> {
        if let KvCacheMode::SlidingWindow { window: 0 } = cfg.mode {
            return Err("sliding-window KV cache window must be > 0".into());
        }
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(match cfg.mode {
                KvCacheMode::Contiguous | KvCacheMode::SlidingWindow { .. } => {
                    LayerCache::Linear(Vec::new())
                }
                KvCacheMode::Paged { block_size } => LayerCache::Paged(PagedPool::new(block_size)?),
            });
        }
        Ok(Self { cfg, layers })
    }

    pub fn config(&self) -> KvCacheConfig {
        self.cfg
    }

    /// Append one token's flattened KV vectors (length `n_kv_heads * head_dim`).
    pub fn append(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> Result<(), String> {
        let expected = self.cfg.n_kv_heads * self.cfg.head_dim;
        if layer >= self.layers.len() {
            return Err("KV cache layer out of range".into());
        }
        if k.len() != expected || v.len() != expected {
            return Err("KV vector shape mismatch".into());
        }
        let entry = KvEntry {
            pos,
            k: VecStore::from_f32(k, self.cfg.precision),
            v: VecStore::from_f32(v, self.cfg.precision),
        };
        match (&mut self.layers[layer], self.cfg.mode) {
            (LayerCache::Linear(vec), KvCacheMode::Contiguous) => {
                vec.push(entry);
            }
            (LayerCache::Linear(vec), KvCacheMode::SlidingWindow { window }) => {
                vec.push(entry);
                if vec.len() > window {
                    let drop_n = vec.len() - window;
                    vec.drain(0..drop_n);
                }
            }
            (LayerCache::Paged(pool), KvCacheMode::Paged { .. }) => {
                pool.push(entry);
            }
            _ => return Err("KV cache internal mode mismatch".into()),
        }
        Ok(())
    }

    /// Read all retained `(pos, k_f32, v_f32)` entries for `layer`.
    pub fn read_layer(&self, layer: usize) -> Result<Vec<KvLayerItem>, String> {
        let Some(cache) = self.layers.get(layer) else {
            return Err("KV cache layer out of range".into());
        };
        Ok(match cache {
            LayerCache::Linear(vec) => vec
                .iter()
                .map(|e| (e.pos, e.k.to_f32(), e.v.to_f32()))
                .collect(),
            LayerCache::Paged(pool) => pool.iter_entries(),
        })
    }

    /// Actual payload storage bytes across all layers.
    pub fn memory_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                LayerCache::Linear(vec) => {
                    vec.iter().map(|e| e.k.byte_len() + e.v.byte_len()).sum()
                }
                LayerCache::Paged(pool) => pool.byte_len(),
            })
            .sum()
    }

    /// Number of physical pages allocated in layer 0 (0 for non-paged caches).
    pub fn page_count(&self) -> usize {
        match self.layers.first() {
            Some(LayerCache::Paged(pool)) => pool.physical_pages(),
            _ => 0,
        }
    }

    /// Number of retained tokens in layer 0.
    pub fn retained_len(&self) -> usize {
        match self.layers.first() {
            Some(LayerCache::Linear(vec)) => vec.len(),
            Some(LayerCache::Paged(pool)) => pool.len,
            None => 0,
        }
    }
}
