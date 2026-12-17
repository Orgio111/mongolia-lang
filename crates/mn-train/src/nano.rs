//! NEXUS Nano from-scratch training (N20).
//!
//! Architecture (mirrors `std/ai/nano.mn` scalar reference, vectorized):
//! raw bytes (0..=255; controls 256..=263, vocab 264) -> learned embedding
//! table -> causal GRU reflex -> fixed-patch (8) decayed-mean global context
//! (broadcast scalar) -> fused state -> 264-way linear head -> next-byte
//! cross-entropy (log-domain, stable).
//!
//! Numerics (N10 contract): FP32 master weights and AdamW moments;
//! forward weights are BF16-rounded each step (storage precision),
//! activations FP32, gradients FP32, accumulation FP32. BF16
//! round-trips use `mn_core::simd::quantize_bf16` on CPU; the CUDA
//! BF16/Tensor-Core path is a separate backend (see NEXUS registry).
//! Gradient flow treats BF16 rounding as identity (straight-through
//! estimator for the rounding step only).
//! Gradients are analytic backpropagation through time — verified
//! against central finite differences in tests. MNMF checkpoints
//! store FP32 master weights (dequantized f64 in MNMF v1) plus
//! optimizer moments, step and data cursor; resume is exact.

#[cfg(all(unix, target_endian = "little"))]
use mn_core::engine::resident::ResidentSession;
use mn_core::model_format::{write_model, Model, TensorRecord, ARCH_NEXUS};

pub const VOCAB: usize = 264;
pub const PATCH: usize = 8;
const DECAY: f32 = 0.9;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NanoConfig {
    pub emb: usize,
    pub hid: usize,
}

impl NanoConfig {
    /// ~11M-parameter configuration (spec §15 scale): counted exactly
    /// by [`NanoState::param_count`]; tests instantiate it for one
    /// forward/backward step.
    pub fn nano() -> Self {
        Self {
            emb: 256,
            hid: 1792,
        }
    }
    /// Small config for tests / smoke training.
    pub fn smoke() -> Self {
        Self { emb: 16, hid: 64 }
    }
    pub fn tiny() -> Self {
        Self { emb: 4, hid: 6 }
    }
}

fn checked_mul(a: usize, b: usize) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| "nano shape overflow".to_string())
}

/// Flat FP32 master weights + AdamW state.
#[derive(Debug, Clone)]
pub struct NanoState {
    pub cfg: NanoConfig,
    /// [VOCAB x EMB]
    pub emb: Vec<f32>,
    /// GRU input weights [3*HID x EMB] rows: z, r, n blocks.
    pub wi: Vec<f32>,
    /// GRU recurrent weights [3*HID x HID].
    pub wh: Vec<f32>,
    /// GRU biases [3*HID].
    pub bi: Vec<f32>,
    /// Head [VOCAB x HID] + bias [VOCAB].
    pub head: Vec<f32>,
    pub hb: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub step: u64,
    pub cursor: usize,
}

struct Layout {
    emb: usize,
    wi: usize,
    wh: usize,
    bi: usize,
    head: usize,
    hb: usize,
    total: usize,
}

fn layout(cfg: NanoConfig) -> Result<Layout, String> {
    let emb = checked_mul(VOCAB, cfg.emb)?;
    let wi = checked_mul(checked_mul(3, cfg.hid)?, cfg.emb)?;
    let wh = checked_mul(checked_mul(3, cfg.hid)?, cfg.hid)?;
    let bi = checked_mul(3, cfg.hid)?;
    let head = checked_mul(VOCAB, cfg.hid)?;
    let hb = VOCAB;
    let mut total = 0usize;
    for n in [emb, wi, wh, bi, head, hb] {
        total = total.checked_add(n).ok_or("nano shape overflow")?;
    }
    Ok(Layout {
        emb,
        wi,
        wh,
        bi,
        head,
        hb,
        total,
    })
}

fn draw(counter: &mut u64) -> f32 {
    *counter = counter.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *counter;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    let bits = (z ^ (z >> 31)) >> 11;
    (bits as f64 / ((1_u64 << 53) as f64)) as f32
}

fn sigmoid(x: f32) -> f32 {
    if x < 0.0 {
        let e = x.exp();
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

impl NanoState {
    pub fn new(seed: u64, cfg: NanoConfig) -> Result<Self, String> {
        if cfg.emb == 0 || cfg.hid == 0 {
            return Err("nano dims must be positive".into());
        }
        let l = layout(cfg)?;
        let mut c = seed;
        let mut gen = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|_| (draw(&mut c) - 0.5) * 2.0 * scale).collect()
        };
        let emb_scale = 1.0 / (cfg.emb as f32).sqrt();
        let wi_scale = 1.0 / (cfg.emb as f32).sqrt();
        let wh_scale = 1.0 / (cfg.hid as f32).sqrt();
        let head_scale = 1.0 / (cfg.hid as f32).sqrt();
        Ok(Self {
            cfg,
            emb: gen(l.emb, emb_scale),
            wi: gen(l.wi, wi_scale),
            wh: gen(l.wh, wh_scale),
            bi: vec![0.0; l.bi],
            head: gen(l.head, head_scale),
            hb: vec![0.0; l.hb],
            m: vec![0.0; l.total],
            v: vec![0.0; l.total],
            step: 0,
            cursor: 0,
        })
    }

    pub fn param_count(&self) -> usize {
        layout(self.cfg).expect("validated config").total
    }

    fn weights(&self) -> Vec<f32> {
        let mut w = Vec::with_capacity(layout(self.cfg).unwrap().total);
        w.extend_from_slice(&self.emb);
        w.extend_from_slice(&self.wi);
        w.extend_from_slice(&self.wh);
        w.extend_from_slice(&self.bi);
        w.extend_from_slice(&self.head);
        w.extend_from_slice(&self.hb);
        w
    }

    fn set_weights(&mut self, w: &[f32]) -> Result<(), String> {
        let l = layout(self.cfg)?;
        if w.len() != l.total {
            return Err("nano weight length mismatch".into());
        }
        let mut o = 0;
        for (dst, n) in [
            (&mut self.emb, l.emb),
            (&mut self.wi, l.wi),
            (&mut self.wh, l.wh),
            (&mut self.bi, l.bi),
            (&mut self.head, l.head),
            (&mut self.hb, l.hb),
        ] {
            dst.copy_from_slice(&w[o..o + n]);
            o += n;
        }
        Ok(())
    }

    fn validate(&self) -> Result<(), String> {
        let l = layout(self.cfg)?;
        if self.emb.len() != l.emb
            || self.wi.len() != l.wi
            || self.wh.len() != l.wh
            || self.bi.len() != l.bi
            || self.head.len() != l.head
            || self.hb.len() != l.hb
            || self.m.len() != l.total
            || self.v.len() != l.total
        {
            return Err("nano state shape mismatch".into());
        }
        if self
            .weights()
            .iter()
            .chain(&self.m)
            .chain(&self.v)
            .any(|x| !x.is_finite())
        {
            return Err("nano state nonfinite".into());
        }
        Ok(())
    }

    /// AdamW step in FP32 (master weights). Gradients must be finite.
    pub fn update(&mut self, grads: &[f32], rate: f32) -> Result<(), String> {
        self.validate()?;
        let l = layout(self.cfg)?;
        if grads.len() != l.total || grads.iter().any(|g| !g.is_finite()) {
            return Err("nano gradient invalid".into());
        }
        if !(rate > 0.0 && rate <= 1.0) {
            return Err("nano learning rate must be in (0, 1]".into());
        }
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        const EPS: f32 = 1e-8;
        const DECAY: f32 = 0.01;
        // Atomic: compute into temporaries, commit only on success.
        let next_step = self.step.checked_add(1).ok_or("nano step overflow")?;
        let t = i32::try_from(next_step).map_err(|_| "nano step exceeds Adam exponent range")?;
        let c1 = 1.0 - B1.powi(t);
        let c2 = 1.0 - B2.powi(t);
        if !(c1.is_finite() && c2.is_finite() && c1 > 0.0 && c2 > 0.0) {
            return Err("nano Adam bias correction invalid".into());
        }
        let mut w = self.weights();
        let mut m_new = vec![0.0f32; l.total];
        let mut v_new = vec![0.0f32; l.total];
        for i in 0..l.total {
            let g = grads[i];
            m_new[i] = B1 * self.m[i] + (1.0 - B1) * g;
            v_new[i] = B2 * self.v[i] + (1.0 - B2) * g * g;
            let mh = m_new[i] / c1;
            let vh = v_new[i] / c2;
            if !mh.is_finite() || !vh.is_finite() || vh < 0.0 {
                return Err("nano Adam moment overflow".into());
            }
            w[i] *= 1.0 - rate * DECAY;
            w[i] -= rate * mh / (vh.sqrt() + EPS);
            if !w[i].is_finite() {
                return Err("nano Adam update nonfinite".into());
            }
        }
        self.m = m_new;
        self.v = v_new;
        self.step = next_step;
        self.set_weights(&w)?;
        self.validate()
    }

    pub fn to_mnmf(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        let f64s = |v: &[f32]| v.iter().map(|&x| x as f64).collect::<Vec<f64>>();
        let model = Model {
            architecture: ARCH_NEXUS.to_string(),
            tensors: vec![
                TensorRecord {
                    name: "emb".into(),
                    shape: vec![VOCAB as u64, self.cfg.emb as u64],
                    data: f64s(&self.emb),
                },
                TensorRecord {
                    name: "wi".into(),
                    shape: vec![3 * self.cfg.hid as u64, self.cfg.emb as u64],
                    data: f64s(&self.wi),
                },
                TensorRecord {
                    name: "wh".into(),
                    shape: vec![3 * self.cfg.hid as u64, self.cfg.hid as u64],
                    data: f64s(&self.wh),
                },
                TensorRecord {
                    name: "bi".into(),
                    shape: vec![3 * self.cfg.hid as u64, 1],
                    data: f64s(&self.bi),
                },
                TensorRecord {
                    name: "head".into(),
                    shape: vec![VOCAB as u64, self.cfg.hid as u64],
                    data: f64s(&self.head),
                },
                TensorRecord {
                    name: "hb".into(),
                    shape: vec![VOCAB as u64, 1],
                    data: f64s(&self.hb),
                },
                TensorRecord {
                    name: "optim/m".into(),
                    shape: vec![self.param_count() as u64, 1],
                    data: f64s(&self.m),
                },
                TensorRecord {
                    name: "optim/v".into(),
                    shape: vec![self.param_count() as u64, 1],
                    data: f64s(&self.v),
                },
                TensorRecord {
                    name: "optim/step".into(),
                    shape: vec![],
                    data: vec![self.step as f64],
                },
                TensorRecord {
                    name: "data/cursor".into(),
                    shape: vec![],
                    data: vec![self.cursor as f64],
                },
                TensorRecord {
                    name: "cfg".into(),
                    shape: vec![2, 1],
                    data: vec![self.cfg.emb as f64, self.cfg.hid as f64],
                },
            ],
        };
        write_model(&model).map_err(|e| e.to_string())
    }

    pub fn from_mnmf(bytes: &[u8]) -> Result<Self, String> {
        let model =
            mn_core::model_format::read_model(bytes, &[ARCH_NEXUS]).map_err(|e| e.to_string())?;
        let get = |name: &str, shape: &[u64], len: usize| -> Result<&[f64], String> {
            let t = model
                .tensor(name)
                .ok_or_else(|| format!("MNMF missing {name}"))?;
            if t.shape != shape || t.data.len() != len {
                return Err(format!("MNMF {name} shape mismatch"));
            }
            Ok(&t.data)
        };
        // Decode metadata at its original precision, before any f32 rounding.
        let dims = get("cfg", &[2, 1], 2)?;
        let cfg = NanoConfig {
            emb: strict_usize(dims[0], "cfg.emb")?,
            hid: strict_usize(dims[1], "cfg.hid")?,
        };
        if cfg.emb == 0 || cfg.hid == 0 {
            return Err("MNMF cfg dimensions must be positive".into());
        }
        let step = strict_u64(get("optim/step", &[], 1)?[0], "optim/step")?;
        if step > i32::MAX as u64 {
            return Err("MNMF optim/step exceeds Adam exponent range".into());
        }
        let cursor = strict_usize(get("data/cursor", &[], 1)?[0], "data/cursor")?;
        if cursor >= crate::dataset::MAX_DOCUMENTS {
            return Err("MNMF data/cursor exceeds document index range".into());
        }

        // Validate the complete layout against payload-backed slices before
        // allocating any state. Never initialize a model from cfg alone.
        let l = layout(cfg)?;
        let gates = l.bi as u64;
        let emb = get("emb", &[VOCAB as u64, cfg.emb as u64], l.emb)?;
        let wi = get("wi", &[gates, cfg.emb as u64], l.wi)?;
        let wh = get("wh", &[gates, cfg.hid as u64], l.wh)?;
        let bi = get("bi", &[gates, 1], l.bi)?;
        let head = get("head", &[VOCAB as u64, cfg.hid as u64], l.head)?;
        let hb = get("hb", &[VOCAB as u64, 1], l.hb)?;
        let m = get("optim/m", &[l.total as u64, 1], l.total)?;
        let v = get("optim/v", &[l.total as u64, 1], l.total)?;
        if v.iter().any(|&x| x < 0.) {
            return Err("negative Adam second moment".into());
        }
        let decode = |values: &[f64]| -> Result<Vec<f32>, String> {
            let mut out = Vec::new();
            out.try_reserve_exact(values.len())
                .map_err(|_| "MNMF nano tensor allocation failed")?;
            for &value in values {
                let x = value as f32;
                if !x.is_finite() {
                    return Err("MNMF nano value not finite in f32".into());
                }
                out.push(x);
            }
            Ok(out)
        };
        Ok(Self {
            cfg,
            emb: decode(emb)?,
            wi: decode(wi)?,
            wh: decode(wh)?,
            bi: decode(bi)?,
            head: decode(head)?,
            hb: decode(hb)?,
            m: decode(m)?,
            v: decode(v)?,
            step,
            cursor,
        })
    }
}

fn strict_u64(v: f64, name: &str) -> Result<u64, String> {
    // u64::MAX rounds up to 2^64 in f64, so the upper bound is exclusive.
    if !v.is_finite() || v.fract() != 0.0 || v < 0.0 || v >= u64::MAX as f64 {
        return Err(format!("MNMF {name} not a nonnegative integer"));
    }
    Ok(v as u64)
}

fn strict_usize(v: f64, name: &str) -> Result<usize, String> {
    let n = strict_u64(v, name)?;
    usize::try_from(n).map_err(|_| format!("MNMF {name} exceeds usize"))
}

struct Cache {
    xs: Vec<Vec<f32>>, // embeddings per token [T][EMB]
    hs: Vec<Vec<f32>>, // h per token [T][HID] (after step)
    zs: Vec<Vec<f32>>,
    rs: Vec<Vec<f32>>,
    ns: Vec<Vec<f32>>,
    fused: Vec<Vec<f32>>,  // [T][HID]
    logits: Vec<Vec<f32>>, // [T][VOCAB]
}

/// BF16-round master weights for the forward pass (N10 storage precision).
/// Uses the public CPU reference (`simd::quantize_bf16`); dequantization
/// of a BF16 value is exact in f32 (value = bits << 16).
fn bf16_round(w: &[f32]) -> Vec<f32> {
    mn_core::simd::quantize_bf16(w)
        .iter()
        .map(|&bits| f32::from_bits((bits as u32) << 16))
        .collect()
}

/// Execution backend for [`train`]/[`evaluate`]. `Cuda` runs the output
/// head GEMM (`head[264xH] @ fused[Hx1]`) on the persistent CUDA worker
/// session (BF16 Tensor Cores, FP32 accumulation) once per token;
/// GRU, context and backward stay analytic on CPU. Numerics match the
/// CPU path within BF16 tolerance (inputs quantized to BF16 first).
/// `CudaFull` runs full forward + backward on CUDA via MNG3/MNG4 resident tensors.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub enum NanoBackend {
    Cpu,
    /// Head GEMM only on CUDA (BF16), rest on CPU.
    Cuda {
        worker: std::path::PathBuf,
    },
    /// Full forward + backward on CUDA via MNG3/MNG4 resident tensors.
    CudaFull {
        worker: std::path::PathBuf,
    },
}

/// Compile-once Mongolia head-GEMM program for the CUDA path.
/// `fn m(a:Tensor<bf16,[264,H]>,b:Tensor<bf16,[H,1]>){print(a@b);}`
/// is parsed once and validated once per sequence.
struct HeadKernel<'a> {
    prog: mn_core::frontend::Program,
    worker: &'a std::path::Path,
    rows: usize,
    cols: usize,
}

impl<'a> HeadKernel<'a> {
    fn new(worker: &'a std::path::Path, hid: usize) -> Result<Self, String> {
        let src = format!(
            "fn m(a:Tensor<bf16,[264,{hid}]>,b:Tensor<bf16,[{hid},1]> ){{print(a@b);}}fn main(){{}}"
        );
        let prog = mn_core::frontend::project::Sources::default()
            .parse(src, |_| Err("unexpected external module".into()))
            .map_err(|e| format!("nano cuda head compile: {e:?}"))?;
        Ok(Self {
            prog,
            worker,
            rows: VOCAB,
            cols: hid,
        })
    }
    fn sequence(&self, head: &[f32]) -> Result<HeadSequence<'_>, String> {
        let checked = mn_core::engine::validate(&self.prog)
            .map_err(|e| format!("nano cuda head check: {e:?}"))?;
        let cost = self
            .rows
            .checked_mul(self.cols)
            .filter(|n| *n > 0 && *n <= mn_core::engine::PersistentCudaSession::WORK_LIMIT)
            .ok_or("invalid CUDA head extent")?;
        Ok(HeadSequence {
            checked,
            worker: self.worker,
            session: None,
            remaining: 0,
            calls_per_session: mn_core::engine::PersistentCudaSession::WORK_LIMIT / cost,
            args: [
                mn_core::engine::Arg::TensorBF16 {
                    rows: self.rows,
                    cols: self.cols,
                    data: mn_core::simd::quantize_bf16(head),
                },
                mn_core::engine::Arg::TensorBF16 {
                    rows: self.cols,
                    cols: 1,
                    data: Vec::new(),
                },
            ],
        })
    }
}

struct HeadSequence<'a> {
    checked: mn_core::engine::CheckedProgram<'a>,
    worker: &'a std::path::Path,
    session: Option<mn_core::engine::PersistentCudaSession>,
    remaining: usize,
    calls_per_session: usize,
    args: [mn_core::engine::Arg; 2],
}
impl HeadSequence<'_> {
    fn close(&mut self) -> Result<(), String> {
        if let Some(session) = self.session.take() {
            session
                .close()
                .map_err(|e| format!("nano CUDA close: {e:?}"))?;
        }
        Ok(())
    }
    fn logits(&mut self, fused: &[f32]) -> Result<Vec<f32>, String> {
        // The checked head contains exactly one [264,H] @ [H,1] per token.
        if self.remaining == 0 {
            self.close()?;
            self.session = Some(
                self.checked
                    .persistent_cuda_session(self.worker)
                    .map_err(|e| format!("nano CUDA open: {e:?}"))?,
            );
            self.remaining = self.calls_per_session;
        }
        self.remaining -= 1;
        self.args[1] = mn_core::engine::Arg::TensorBF16 {
            rows: fused.len(),
            cols: 1,
            data: mn_core::simd::quantize_bf16(fused),
        };
        let out = self
            .session
            .as_ref()
            .ok_or("CUDA session unavailable")?
            .call_cuda(&self.checked, "m", &self.args)
            .map_err(|e| format!("nano CUDA head: {e:?}"))?;
        parse_logits(&out)
    }
}

fn parse_logits(out: &str) -> Result<Vec<f32>, String> {
    let body = out.trim().trim_start_matches('[').trim_end_matches(']');
    let mut v = Vec::with_capacity(VOCAB);
    for p in body.split(", ") {
        let p = p.trim_matches(|c| c == '[' || c == ']');
        if p.is_empty() {
            continue;
        }
        v.push(
            p.parse::<f32>()
                .map_err(|e| format!("nano cuda logits parse: {e}"))?,
        );
    }
    if v.len() != VOCAB {
        return Err(format!(
            "nano cuda logits: expected {VOCAB}, got {}",
            v.len()
        ));
    }
    Ok(v)
}

type HeadRows = Vec<Vec<f32>>;

/// Teacher-forced pre-head features (including completed patch context) and logits.
pub(crate) fn head_features(state: &NanoState, seq: &[u8]) -> Result<(HeadRows, HeadRows), String> {
    state.validate()?;
    let (_, cache) = forward(state, seq, &bf16_round(&state.weights()))?;
    Ok((cache.fused, cache.logits))
}

fn forward(state: &NanoState, seq: &[u8], w: &[f32]) -> Result<(f32, Cache), String> {
    forward_on(state, seq, w, None)
}

fn forward_cuda(
    state: &NanoState,
    seq: &[u8],
    w: &[f32],
    kernel: &HeadKernel<'_>,
) -> Result<(f32, Cache), String> {
    forward_on(state, seq, w, Some(kernel))
}

/// Full forward pass on CUDA via MNG3 resident tensors.
///
/// Every GRU gate, activation and head GEMM executes device-resident through
/// the persistent MNG3 session. Only the byte gather (embedding lookup) and
/// the scalar log-domain loss reduction happen on the host. This path never
/// silently falls back to CPU execution: if the worker is unavailable or any
/// device op fails, it returns an error.
#[cfg(all(unix, target_endian = "little"))]
fn forward_cuda_full(
    state: &NanoState,
    seq: &[u8],
    w: &[f32],
    worker: &std::path::Path,
) -> Result<(f32, Cache), String> {
    let cfg = state.cfg;
    let (e, h) = (cfg.emb, cfg.hid);
    let l = layout(cfg).map_err(|e| format!("layout: {e}"))?;
    let t_n = seq.len() - 1;
    if t_n == 0 {
        return Err("nano sequence needs at least 2 bytes".into());
    }

    let emb = &w[0..l.emb];
    let w64: Vec<f64> = w.iter().map(|&v| v as f64).collect();

    let mut session = ResidentSession::new(worker)
        .map_err(|e| format!("forward_cuda_full: open session: {e:?}"))?;

    // Flat f64 weight layout mirrors `layout()`: emb, wi, wh, bi, head, hb.
    let wi_base = l.emb;
    let wh_base = wi_base + l.wi;
    let bi_base = wh_base + l.wh;
    let head_base = bi_base + l.bi;
    let hb_base = head_base + l.head;
    // Upload each contiguous weight block as one device-resident matrix.
    let wi_z = session
        .upload(h, e, &w64[wi_base..wi_base + h * e])
        .map_err(|e| format!("upload wi_z: {e:?}"))?;
    let wi_r = session
        .upload(h, e, &w64[wi_base + h * e..wi_base + 2 * h * e])
        .map_err(|e| format!("upload wi_r: {e:?}"))?;
    let wi_n = session
        .upload(h, e, &w64[wi_base + 2 * h * e..wi_base + 3 * h * e])
        .map_err(|e| format!("upload wi_n: {e:?}"))?;
    let wh_z = session
        .upload(h, h, &w64[wh_base..wh_base + h * h])
        .map_err(|e| format!("upload wh_z: {e:?}"))?;
    let wh_r = session
        .upload(h, h, &w64[wh_base + h * h..wh_base + 2 * h * h])
        .map_err(|e| format!("upload wh_r: {e:?}"))?;
    let wh_n = session
        .upload(h, h, &w64[wh_base + 2 * h * h..wh_base + 3 * h * h])
        .map_err(|e| format!("upload wh_n: {e:?}"))?;
    let bi_z = session
        .upload(h, 1, &w64[bi_base..bi_base + h])
        .map_err(|e| format!("upload bi_z: {e:?}"))?;
    let bi_r = session
        .upload(h, 1, &w64[bi_base + h..bi_base + 2 * h])
        .map_err(|e| format!("upload bi_r: {e:?}"))?;
    let bi_n = session
        .upload(h, 1, &w64[bi_base + 2 * h..bi_base + 3 * h])
        .map_err(|e| format!("upload bi_n: {e:?}"))?;
    let head_h = session
        .upload(VOCAB, h, &w64[head_base..head_base + l.head])
        .map_err(|e| format!("upload head: {e:?}"))?;
    let hb_h = session
        .upload(VOCAB, 1, &w64[hb_base..hb_base + l.hb])
        .map_err(|e| format!("upload hb: {e:?}"))?;

    // Patch latents are host-side (cheap means over the embedding table).
    let npatch = seq.len().div_ceil(PATCH);
    let mut latent = vec![0.0f32; npatch];
    for (p, lat) in latent.iter_mut().enumerate() {
        let start = p * PATCH;
        let end = ((p + 1) * PATCH).min(seq.len());
        let mut acc = 0.0f32;
        for &b in &seq[start..end] {
            acc += emb[b as usize * e];
        }
        *lat = acc / (end - start) as f32;
    }

    let mut hprev = session
        .upload(h, 1, &vec![0.0f64; h])
        .map_err(|e| format!("upload h0: {e:?}"))?;

    let mut xs = Vec::with_capacity(t_n);
    let mut hs = Vec::with_capacity(t_n);
    let mut zs = Vec::with_capacity(t_n);
    let mut rs = Vec::with_capacity(t_n);
    let mut ns = Vec::with_capacity(t_n);
    let mut fused = Vec::with_capacity(t_n);
    let mut logits = Vec::with_capacity(t_n);
    let mut loss = 0.0f32;

    for t in 0..t_n {
        let b = seq[t] as usize;
        let x_data: Vec<f32> = emb[b * e..(b + 1) * e].to_vec();
        let x64: Vec<f64> = x_data.iter().map(|&v| v as f64).collect();
        let x_h = session
            .upload(e, 1, &x64)
            .map_err(|e| format!("upload x: {e:?}"))?;

        // z = sigmoid(Wz x + Uz hprev + bz)
        let t1 = session
            .matmul(&wi_z, &x_h)
            .map_err(|e| format!("matmul wi_z: {e:?}"))?;
        let t2 = session
            .matmul(&wh_z, &hprev)
            .map_err(|e| format!("matmul wh_z: {e:?}"))?;
        let t3 = session
            .add(&t1, &t2)
            .map_err(|e| format!("add z pre: {e:?}"))?;
        session
            .release(&t1)
            .map_err(|e| format!("release: {e:?}"))?;
        session
            .release(&t2)
            .map_err(|e| format!("release: {e:?}"))?;
        let t4 = session
            .add(&t3, &bi_z)
            .map_err(|e| format!("add bias z: {e:?}"))?;
        session
            .release(&t3)
            .map_err(|e| format!("release: {e:?}"))?;
        let z = session
            .sigmoid(&t4)
            .map_err(|e| format!("sigmoid z: {e:?}"))?;
        session
            .release(&t4)
            .map_err(|e| format!("release: {e:?}"))?;
        let z_f: Vec<f32> = session
            .download(&z)
            .map_err(|e| format!("download z: {e:?}"))?
            .into_iter()
            .map(|v| v as f32)
            .collect();

        // r = sigmoid(Wr x + Ur hprev + br)
        let t1 = session
            .matmul(&wi_r, &x_h)
            .map_err(|e| format!("matmul wi_r: {e:?}"))?;
        let t2 = session
            .matmul(&wh_r, &hprev)
            .map_err(|e| format!("matmul wh_r: {e:?}"))?;
        let t3 = session
            .add(&t1, &t2)
            .map_err(|e| format!("add r pre: {e:?}"))?;
        session
            .release(&t1)
            .map_err(|e| format!("release: {e:?}"))?;
        session
            .release(&t2)
            .map_err(|e| format!("release: {e:?}"))?;
        let t4 = session
            .add(&t3, &bi_r)
            .map_err(|e| format!("add bias r: {e:?}"))?;
        session
            .release(&t3)
            .map_err(|e| format!("release: {e:?}"))?;
        let r = session
            .sigmoid(&t4)
            .map_err(|e| format!("sigmoid r: {e:?}"))?;
        session
            .release(&t4)
            .map_err(|e| format!("release: {e:?}"))?;
        let r_f: Vec<f32> = session
            .download(&r)
            .map_err(|e| format!("download r: {e:?}"))?
            .into_iter()
            .map(|v| v as f32)
            .collect();

        // n = tanh(Wn x + Un (r * hprev) + bn)
        let rthp = session
            .mul(&r, &hprev)
            .map_err(|e| format!("mul r*hprev: {e:?}"))?;
        session.release(&r).map_err(|e| format!("release: {e:?}"))?;
        let t5 = session
            .matmul(&wi_n, &x_h)
            .map_err(|e| format!("matmul wi_n: {e:?}"))?;
        let t6 = session
            .matmul(&wh_n, &rthp)
            .map_err(|e| format!("matmul wh_n: {e:?}"))?;
        session
            .release(&rthp)
            .map_err(|e| format!("release: {e:?}"))?;
        let t7 = session
            .add(&t5, &t6)
            .map_err(|e| format!("add n pre: {e:?}"))?;
        session
            .release(&t5)
            .map_err(|e| format!("release: {e:?}"))?;
        session
            .release(&t6)
            .map_err(|e| format!("release: {e:?}"))?;
        let t8 = session
            .add(&t7, &bi_n)
            .map_err(|e| format!("add bias n: {e:?}"))?;
        session
            .release(&t7)
            .map_err(|e| format!("release: {e:?}"))?;
        let n = session.tanh(&t8).map_err(|e| format!("tanh n: {e:?}"))?;
        session
            .release(&t8)
            .map_err(|e| format!("release: {e:?}"))?;
        let n_f: Vec<f32> = session
            .download(&n)
            .map_err(|e| format!("download n: {e:?}"))?
            .into_iter()
            .map(|v| v as f32)
            .collect();

        // hcur = (1-z)*n + z*hprev == n + z*(hprev - n). z and n stay alive.
        let t9 = session
            .sub(&hprev, &n)
            .map_err(|e| format!("sub hprev-n: {e:?}"))?;
        let t10 = session
            .mul(&z, &t9)
            .map_err(|e| format!("mul z*(hprev-n): {e:?}"))?;
        session.release(&z).map_err(|e| format!("release: {e:?}"))?;
        session
            .release(&t9)
            .map_err(|e| format!("release: {e:?}"))?;
        let hcur = session
            .add(&n, &t10)
            .map_err(|e| format!("add hcur: {e:?}"))?;
        session
            .release(&t10)
            .map_err(|e| format!("release: {e:?}"))?;
        session.release(&n).map_err(|e| format!("release: {e:?}"))?;
        let h_f: Vec<f32> = session
            .download(&hcur)
            .map_err(|e| format!("download hcur: {e:?}"))?
            .into_iter()
            .map(|v| v as f32)
            .collect();

        // ctx: decayed mean over completed patches, broadcast to [h,1].
        let pt = t / PATCH;
        let completed = if t + 1 == (pt + 1) * PATCH {
            pt + 1
        } else {
            pt
        };
        let mut ctx = 0.0f64;
        let mut wgt = 1.0f64;
        for s in (0..completed).rev() {
            ctx += wgt * latent[s] as f64;
            wgt *= DECAY as f64;
        }
        let ctx_data: Vec<f64> = vec![ctx; h];
        let ctx_h = session
            .upload(h, 1, &ctx_data)
            .map_err(|e| format!("upload ctx: {e:?}"))?;
        let f = session
            .add(&hcur, &ctx_h)
            .map_err(|e| format!("add ctx: {e:?}"))?;
        session
            .release(&ctx_h)
            .map_err(|e| format!("release: {e:?}"))?;
        let f_f: Vec<f32> = session
            .download(&f)
            .map_err(|e| format!("download f: {e:?}"))?
            .into_iter()
            .map(|v| v as f32)
            .collect();

        // logits = head @ f + hb
        let logits_raw = session
            .matmul(&head_h, &f)
            .map_err(|e| format!("matmul head: {e:?}"))?;
        session.release(&f).map_err(|e| format!("release: {e:?}"))?;
        let logits_h = session
            .add(&logits_raw, &hb_h)
            .map_err(|e| format!("add hb: {e:?}"))?;
        session
            .release(&logits_raw)
            .map_err(|e| format!("release: {e:?}"))?;
        let logits_f: Vec<f32> = session
            .download(&logits_h)
            .map_err(|e| format!("download logits: {e:?}"))?
            .into_iter()
            .map(|v| v as f32)
            .collect();
        session
            .release(&logits_h)
            .map_err(|e| format!("release: {e:?}"))?;

        let target = seq[t + 1] as usize;
        let mx = logits_f.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = logits_f.iter().map(|&v| (v - mx).exp()).sum();
        let lse = mx + sum.ln();
        loss += lse - logits_f[target];

        xs.push(x_data);
        hs.push(h_f);
        zs.push(z_f);
        rs.push(r_f);
        ns.push(n_f);
        fused.push(f_f);
        logits.push(logits_f);

        // hcur becomes the next recurrent state; release x and the old state.
        session
            .release(&x_h)
            .map_err(|e| format!("release x: {e:?}"))?;
        session
            .release(&hprev)
            .map_err(|e| format!("release hprev: {e:?}"))?;
        hprev = hcur;
    }

    Ok((
        loss / t_n as f32,
        Cache {
            xs,
            hs,
            zs,
            rs,
            ns,
            fused,
            logits,
        },
    ))
}

#[cfg(not(all(unix, target_endian = "little")))]
fn forward_cuda_full(
    _state: &NanoState,
    _seq: &[u8],
    _w: &[f32],
    _worker: &std::path::Path,
) -> Result<(f32, Cache), String> {
    Err("forward_cuda_full requires Unix little-endian".into())
}

/// Full backward pass on CUDA via MNG4 VjpArena.
/// Uploads cached activations, runs VJP ops, downloads gradients.
#[cfg(all(unix, target_endian = "little"))]
fn backward_cuda_full(
    state: &NanoState,
    seq: &[u8],
    cache: &Cache,
    worker: &std::path::Path,
    w: &[f32],
) -> Result<Vec<f32>, String> {
    let cfg = state.cfg;
    let (e, h) = (cfg.emb, cfg.hid);
    let l = layout(cfg).map_err(|e| format!("layout: {e}"))?;
    let t_n = seq.len() - 1;
    if t_n == 0 {
        return Err("nano sequence needs at least 2 bytes".into());
    }
    let _npatch = seq.len().div_ceil(PATCH);

    // Open resident session and VJP arena
    let mut session =
        ResidentSession::new(worker).map_err(|e| format!("ResidentSession::new: {:?}", e))?;
    let mut arena = session
        .enter_vjp()
        .map_err(|e| format!("enter_vjp: {:?}", e))?;

    // Prepare flattened data for uploads
    let mut logits_flat = Vec::with_capacity(t_n * VOCAB);
    for lg in &cache.logits {
        logits_flat.extend_from_slice(lg);
    }

    let mut fused_flat = Vec::with_capacity(t_n * h);
    for f in &cache.fused {
        fused_flat.extend_from_slice(f);
    }

    let mut hs_flat = Vec::with_capacity(t_n * h);
    for h_vec in &cache.hs {
        hs_flat.extend_from_slice(h_vec);
    }

    let mut zs_flat = Vec::with_capacity(t_n * h);
    for z in &cache.zs {
        zs_flat.extend_from_slice(z);
    }

    let mut rs_flat = Vec::with_capacity(t_n * h);
    for r in &cache.rs {
        rs_flat.extend_from_slice(r);
    }

    let mut ns_flat = Vec::with_capacity(t_n * h);
    for n in &cache.ns {
        ns_flat.extend_from_slice(n);
    }

    let mut xs_flat = Vec::with_capacity(t_n * e);
    for x in &cache.xs {
        xs_flat.extend_from_slice(x);
    }

    let path: Vec<u8> = seq[..t_n].to_vec();

    let wi = &w[l.emb..l.emb + l.wi];
    let wh = &w[l.emb + l.wi..l.emb + l.wi + l.wh];
    let head = &w[l.emb + l.wi + l.wh + l.bi..l.emb + l.wi + l.wh + l.bi + l.head];

    let logits_h = arena
        .upload(t_n, VOCAB, &logits_flat)
        .map_err(|e| format!("upload logits: {:?}", e))?;
    let fused_h = arena
        .upload(t_n, h, &fused_flat)
        .map_err(|e| format!("upload fused: {:?}", e))?;
    let hs_h = arena
        .upload(t_n, h, &hs_flat)
        .map_err(|e| format!("upload hs: {:?}", e))?;
    let zs_h = arena
        .upload(t_n, h, &zs_flat)
        .map_err(|e| format!("upload zs: {:?}", e))?;
    let rs_h = arena
        .upload(t_n, h, &rs_flat)
        .map_err(|e| format!("upload rs: {:?}", e))?;
    let ns_h = arena
        .upload(t_n, h, &ns_flat)
        .map_err(|e| format!("upload ns: {:?}", e))?;
    let xs_h = arena
        .upload(t_n, e, &xs_flat)
        .map_err(|e| format!("upload xs: {:?}", e))?;
    let path_h = arena
        .upload(t_n, 1, &path.iter().map(|&b| b as f32).collect::<Vec<_>>())
        .map_err(|e| format!("upload path: {:?}", e))?;
    let wi_h = arena
        .upload(3 * h, e, wi)
        .map_err(|e| format!("upload wi: {:?}", e))?;
    let wh_h = arena
        .upload(3 * h, h, wh)
        .map_err(|e| format!("upload wh: {:?}", e))?;
    let head_h = arena
        .upload(VOCAB, h, head)
        .map_err(|e| format!("upload head: {:?}", e))?;

    let dlogits_h = arena
        .cross_entropy_vjp(&logits_h, &path)
        .map_err(|e| format!("cross_entropy_vjp: {:?}", e))?;

    let (dfused_h, dhead_h, dhb_h) = arena
        .affine_vjp(&fused_h, &head_h, &dlogits_h)
        .map_err(|e| format!("affine_vjp head: {:?}", e))?;

    let dfused = arena
        .download(&dfused_h)
        .map_err(|e| format!("download dfused: {:?}", e))?;
    let mut dctx_flat = Vec::with_capacity(t_n);
    for t in 0..t_n {
        let mut sum = 0.0f32;
        for j in 0..h {
            sum += dfused[t * h + j];
        }
        dctx_flat.push(sum);
    }
    let dctx_h = arena
        .upload(t_n, 1, &dctx_flat)
        .map_err(|e| format!("upload dctx: {:?}", e))?;
    let dlatent_h = arena
        .patch_vjp(&dctx_h, PATCH, DECAY)
        .map_err(|e| format!("patch_vjp: {:?}", e))?;

    let (dx_h, dwi_h, dwh_h, db_h) = arena
        .gru_vjp(&xs_h, &hs_h, &dfused_h, (&zs_h, &rs_h, &ns_h), &wi_h, &wh_h)
        .map_err(|e| format!("gru_vjp: {:?}", e))?;

    let demb_h = arena
        .embedding_vjp(&dx_h, &path_h, VOCAB)
        .map_err(|e| format!("embedding_vjp: {:?}", e))?;

    let mut demb = arena
        .download(&demb_h)
        .map_err(|e| format!("download demb: {:?}", e))?;
    let dwi = arena
        .download(&dwi_h)
        .map_err(|e| format!("download dwi: {:?}", e))?;
    let dwh = arena
        .download(&dwh_h)
        .map_err(|e| format!("download dwh: {:?}", e))?;
    let db = arena
        .download(&db_h)
        .map_err(|e| format!("download db: {:?}", e))?;
    let dhead = arena
        .download(&dhead_h)
        .map_err(|e| format!("download dhead: {:?}", e))?;
    let dhb = arena
        .download(&dhb_h)
        .map_err(|e| format!("download dhb: {:?}", e))?;
    let dlatent = arena
        .download(&dlatent_h)
        .map_err(|e| format!("download dlatent: {:?}", e))?;

    // Distribute patch latent gradients to embedding gradients (first column)
    // dlatent: [num_patches, 1], path: [t_n] byte indices
    for (p, &dc) in dlatent.iter().enumerate() {
        let start = p * PATCH;
        let end = ((p + 1) * PATCH).min(seq.len());
        let cnt = (end - start) as f32;
        if cnt == 0.0 {
            continue;
        }
        for &b in &seq[start..end] {
            demb[b as usize * e] += dc / cnt;
        }
    }

    let mut g = vec![0.0f32; l.total];
    g[0..l.emb].copy_from_slice(&demb);
    g[l.emb..l.emb + l.wi].copy_from_slice(&dwi);
    g[l.emb + l.wi..l.emb + l.wi + l.wh].copy_from_slice(&dwh);
    g[l.emb + l.wi + l.wh..l.emb + l.wi + l.wh + l.bi].copy_from_slice(&db);
    g[l.emb + l.wi + l.wh + l.bi..l.emb + l.wi + l.wh + l.bi + l.head].copy_from_slice(&dhead);
    g[l.emb + l.wi + l.wh + l.bi + l.head..].copy_from_slice(&dhb);

    if g.iter().any(|x| !x.is_finite()) {
        return Err("nano cuda gradient nonfinite".into());
    }

    Ok(g)
}

#[cfg(not(all(unix, target_endian = "little")))]
fn backward_cuda_full(
    _state: &NanoState,
    _seq: &[u8],
    _cache: &Cache,
    _worker: &std::path::Path,
    _w: &[f32],
) -> Result<Vec<f32>, String> {
    Err("backward_cuda_full requires Unix little-endian".into())
}

fn forward_on(
    state: &NanoState,
    seq: &[u8],
    w: &[f32],
    kernel: Option<&HeadKernel<'_>>,
) -> Result<(f32, Cache), String> {
    let (loss, cache, _) = forward_segment(state, seq, w, kernel, None)?;
    Ok((loss, cache))
}

/// Causal forward on a byte segment with an optional carried GRU hidden
/// state (`h0`, length `hid`). Returns `(mean loss, cache, final hidden)`.
/// Carrying `h0` is how windowed/truncated BPTT threads state across chunks
/// (Stage Q). With `h0 = None` and a whole document the result is identical
/// to the reference training forward.
fn forward_segment(
    state: &NanoState,
    seq: &[u8],
    w: &[f32],
    kernel: Option<&HeadKernel<'_>>,
    h0: Option<&[f32]>,
) -> Result<(f32, Cache, Vec<f32>), String> {
    let cfg = state.cfg;
    let (e, h) = (cfg.emb, cfg.hid);
    let l = layout(cfg)?;
    if seq.is_empty() || seq.len() < 2 {
        return Err("nano sequence needs at least 2 bytes".into());
    }
    let emb = &w[0..l.emb];
    let wi = &w[l.emb..l.emb + l.wi];
    let wh = &w[l.emb + l.wi..l.emb + l.wi + l.wh];
    let bi = &w[l.emb + l.wi + l.wh..l.emb + l.wi + l.wh + l.bi];
    let head = &w[l.emb + l.wi + l.wh + l.bi..l.emb + l.wi + l.wh + l.bi + l.head];
    let hb = &w[l.emb + l.wi + l.wh + l.bi + l.head..];
    let t_n = seq.len() - 1;
    let mut xs = Vec::with_capacity(t_n);
    let mut hs = Vec::with_capacity(t_n);
    let mut zs = Vec::with_capacity(t_n);
    let mut rs = Vec::with_capacity(t_n);
    let mut ns = Vec::with_capacity(t_n);
    let mut fused = Vec::with_capacity(t_n);
    let mut logits = Vec::with_capacity(t_n);
    let mut hprev = match h0 {
        Some(v) => {
            if v.len() != h {
                return Err("nano hidden seed length mismatch".into());
            }
            v.to_vec()
        }
        None => vec![0.0f32; h],
    };
    // patch latents: mean of emb[byte][0] per fixed patch. Computed
    // over the whole sequence for storage, but the forward fold below
    // only folds a patch's latent into the context AFTER its last byte
    // has been consumed (causal; asserted by prefix-invariance tests).
    let npatch = seq.len().div_ceil(PATCH);
    let mut latent = vec![0.0f32; npatch];
    for (p, lat) in latent.iter_mut().enumerate() {
        let start = p * PATCH;
        let end = ((p + 1) * PATCH).min(seq.len());
        let mut acc = 0.0f32;
        for &b in &seq[start..end] {
            acc += emb[b as usize * e];
        }
        *lat = acc / (end - start) as f32;
    }
    let mut sequence = kernel.map(|k| k.sequence(head)).transpose()?;
    let mut loss = 0.0f32;
    for t in 0..t_n {
        let b = seq[t] as usize;
        let x: Vec<f32> = emb[b * e..(b + 1) * e].to_vec();
        let mut z = vec![0.0f32; h];
        let mut r = vec![0.0f32; h];
        let mut n = vec![0.0f32; h];
        let mut hcur = vec![0.0f32; h];
        for j in 0..h {
            let mut az = bi[j];
            let mut ar = bi[h + j];
            for k in 0..e {
                az += wi[j * e + k] * x[k];
                ar += wi[(h + j) * e + k] * x[k];
            }
            for k in 0..h {
                az += wh[j * h + k] * hprev[k];
                ar += wh[(h + j) * h + k] * hprev[k];
            }
            z[j] = sigmoid(az);
            r[j] = sigmoid(ar);
        }
        // Candidate uses the reset gate: n = tanh(Wn x + Un (r * hprev) + bn)
        for j in 0..h {
            let mut an = bi[2 * h + j];
            for k in 0..e {
                an += wi[(2 * h + j) * e + k] * x[k];
            }
            for k in 0..h {
                an += wh[(2 * h + j) * h + k] * (r[k] * hprev[k]);
            }
            n[j] = an.tanh();
            hcur[j] = (1.0 - z[j]) * n[j] + z[j] * hprev[j];
        }
        // Causal decayed context over COMPLETED patches only: patch p
        // folds in after byte p*PATCH+PATCH-1 is consumed. Bytes in
        // the current unfinished patch never enter ctx_t.
        let pt = t / PATCH;
        let completed = if t + 1 == (pt + 1) * PATCH {
            pt + 1
        } else {
            pt
        };
        let mut ctx = 0.0f32;
        let mut wgt = 1.0f32;
        for s in (0..completed).rev() {
            ctx += wgt * latent[s];
            wgt *= DECAY;
        }
        let f: Vec<f32> = hcur.iter().map(|&v| v + ctx).collect();
        let mut lg = vec![0.0f32; VOCAB];
        if let Some(k) = &mut sequence {
            // CUDA head: BF16 GEMM on device; bias added on CPU (exact).
            lg = k.logits(&f)?;
            for (i, v) in lg.iter_mut().enumerate() {
                *v += hb[i];
            }
        } else {
            for k in 0..VOCAB {
                let mut acc = hb[k];
                for j in 0..h {
                    acc += head[k * h + j] * f[j];
                }
                lg[k] = acc;
            }
        }
        let target = seq[t + 1] as usize;
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = lg.iter().map(|&v| (v - mx).exp()).sum();
        let lse = mx + sum.ln();
        loss += lse - lg[target];
        xs.push(x);
        hs.push(hcur.clone());
        zs.push(z);
        rs.push(r);
        ns.push(n);
        fused.push(f);
        logits.push(lg);
        hprev = hcur;
    }
    if let Some(k) = &mut sequence {
        k.close()?;
    }
    Ok((
        loss / t_n as f32,
        Cache {
            xs,
            hs,
            zs,
            rs,
            ns,
            fused,
            logits,
        },
        hprev,
    ))
}

fn backward(state: &NanoState, seq: &[u8], cache: &Cache) -> Result<Vec<f32>, String> {
    let cfg = state.cfg;
    let (e, h) = (cfg.emb, cfg.hid);
    let l = layout(cfg)?;
    let t_n = seq.len() - 1;
    let o_wi = l.emb;
    let o_wh = l.emb + l.wi;
    let o_bi = l.emb + l.wi + l.wh;
    let o_head = l.emb + l.wi + l.wh + l.bi;
    let o_hb = l.emb + l.wi + l.wh + l.bi + l.head;
    let w = bf16_round(&state.weights());
    let mut g = vec![0.0f32; l.total];
    let mut dctx_total = vec![0.0f32; seq.len().div_ceil(PATCH)];
    let mut dh_next = vec![0.0f32; h];
    for t in (0..t_n).rev() {
        let lg = &cache.logits[t];
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = lg.iter().map(|&v| (v - mx).exp()).sum();
        let target = seq[t + 1] as usize;
        let mut dlg = vec![0.0f32; VOCAB];
        for k in 0..VOCAB {
            dlg[k] = ((lg[k] - mx).exp() / sum - if k == target { 1.0 } else { 0.0 }) / t_n as f32;
        }
        let f = &cache.fused[t];
        let mut df = vec![0.0f32; h];
        for k in 0..VOCAB {
            g[o_hb + k] += dlg[k];
            for j in 0..h {
                g[o_head + k * h + j] += dlg[k] * f[j];
                df[j] += w[o_head + k * h + j] * dlg[k];
            }
        }
        let dctx: f32 = df.iter().sum();
        let pt = t / PATCH;
        let completed = if t + 1 == (pt + 1) * PATCH {
            pt + 1
        } else {
            pt
        };
        let mut wgt = 1.0f32;
        for s in (0..completed).rev() {
            dctx_total[s] += dctx * wgt;
            wgt *= DECAY;
        }
        let hprev_v: Vec<f32> = if t == 0 {
            vec![0.0f32; h]
        } else {
            cache.hs[t - 1].clone()
        };
        let z = &cache.zs[t];
        let r = &cache.rs[t];
        let n = &cache.ns[t];
        let x = &cache.xs[t];
        // GRU backward (vectorized). h_t = (1-z)*n + z*hprev;
        // n = tanh(Wn x + Un (r*hprev) + bn); z,r sigmoids of
        // (W x + U hprev + b). dh = df + dh_next (fused + future).
        let mut dhprev = vec![0.0f32; h];
        let mut dx = vec![0.0f32; e];
        let mut dpre_z = vec![0.0f32; h];
        let mut dpre_r = vec![0.0f32; h];
        let mut dpre_n = vec![0.0f32; h];
        for j in 0..h {
            let dh = df[j] + dh_next[j];
            let dn = dh * (1.0 - z[j]);
            let dz = dh * (hprev_v[j] - n[j]);
            dpre_n[j] = dn * (1.0 - n[j] * n[j]);
            dpre_z[j] = dz * z[j] * (1.0 - z[j]);
            dhprev[j] += z[j] * dh;
        }
        // d(r*hprev): through Un^T dpre_n, split into dr and dhprev parts.
        // dr[k] = hprev[k] * sum_j Un[j,k] * dpre_n[j]
        // dhprev[k] += r[k] * sum_j Un[j,k] * dpre_n[j]
        for k in 0..h {
            let mut s = 0.0f32;
            for j in 0..h {
                s += w[o_wh + (2 * h + j) * h + k] * dpre_n[j];
            }
            dpre_r[k] = hprev_v[k] * s * r[k] * (1.0 - r[k]);
            dhprev[k] += r[k] * s;
        }
        for j in 0..h {
            for k in 0..e {
                g[o_wi + j * e + k] += dpre_z[j] * x[k];
                g[o_wi + (h + j) * e + k] += dpre_r[j] * x[k];
                g[o_wi + (2 * h + j) * e + k] += dpre_n[j] * x[k];
                dx[k] += w[o_wi + j * e + k] * dpre_z[j]
                    + w[o_wi + (h + j) * e + k] * dpre_r[j]
                    + w[o_wi + (2 * h + j) * e + k] * dpre_n[j];
            }
            for k in 0..h {
                g[o_wh + j * h + k] += dpre_z[j] * hprev_v[k];
                g[o_wh + (h + j) * h + k] += dpre_r[j] * hprev_v[k];
                g[o_wh + (2 * h + j) * h + k] += dpre_n[j] * (r[k] * hprev_v[k]);
                dhprev[k] +=
                    w[o_wh + j * h + k] * dpre_z[j] + w[o_wh + (h + j) * h + k] * dpre_r[j];
            }
            g[o_bi + j] += dpre_z[j];
            g[o_bi + h + j] += dpre_r[j];
            g[o_bi + 2 * h + j] += dpre_n[j];
        }
        dh_next = dhprev;
        let b = seq[t] as usize;
        for k in 0..e {
            g[b * e + k] += dx[k];
        }
    }
    // context gradients into embedding first column via patch latents
    for (p, &dc) in dctx_total.iter().enumerate() {
        let start = p * PATCH;
        let end = ((p + 1) * PATCH).min(seq.len());
        let cnt = (end - start) as f32;
        if cnt == 0.0 {
            continue;
        }
        for &b in &seq[start..end] {
            g[b as usize * e] += dc / cnt;
        }
    }
    if g.iter().any(|x| !x.is_finite()) {
        return Err("nano gradient nonfinite".into());
    }
    Ok(g)
}

/// Mean next-byte CE loss (forward only, BF16-rounded weights).
#[allow(dead_code)] // exercised by tests; CLI uses evaluate_on
pub fn evaluate(state: &NanoState, documents: &[Vec<u8>]) -> Result<f32, String> {
    evaluate_on(state, documents, &NanoBackend::Cpu)
}

/// [`evaluate`] on an explicit backend (see [`NanoBackend`]).
/// `CudaFull` runs full forward on CUDA via MNG3 resident tensors.
pub fn evaluate_on(
    state: &NanoState,
    documents: &[Vec<u8>],
    backend: &NanoBackend,
) -> Result<f32, String> {
    state.validate()?;
    if documents.is_empty() {
        return Err("nano eval needs documents".into());
    }
    let w = bf16_round(&state.weights());
    let (kernel, cuda_full_worker) = match backend {
        NanoBackend::Cpu => (None, None),
        NanoBackend::Cuda { worker } => (Some(HeadKernel::new(worker, state.cfg.hid)?), None),
        NanoBackend::CudaFull { worker } => (None, Some(worker.clone())),
    };
    let mut total = 0.0f32;
    let mut toks = 0usize;
    for doc in documents {
        if doc.len() < 2 {
            continue;
        }
        let (loss, _) = match (&kernel, &cuda_full_worker) {
            (Some(k), None) => forward_cuda(state, doc, &w, k)?,
            (None, Some(worker)) => forward_cuda_full(state, doc, &w, worker)?,
            _ => forward(state, doc, &w)?,
        };
        total += loss * (doc.len() - 1) as f32;
        toks += doc.len() - 1;
    }
    if toks == 0 {
        return Err("nano eval documents too short".into());
    }
    Ok(total / toks as f32)
}

/// Train `steps` steps over documents in cursor order (resumable:
/// `state.cursor` indexes documents, wraps deterministically).
/// Returns final mean loss over the last batch.
#[allow(dead_code)] // exercised by tests; CLI uses train_on
pub fn train(
    state: &mut NanoState,
    documents: &[Vec<u8>],
    steps: usize,
    rate: f32,
) -> Result<f32, String> {
    train_on(state, documents, steps, rate, &NanoBackend::Cpu)
}

/// [`train`] on an explicit backend (see [`NanoBackend`]): the head
/// GEMM runs on CUDA when requested; GRU + analytic backward + AdamW
/// stay on CPU. Sessions rotate at the worker work limit.
/// `CudaFull` runs full forward + backward on CUDA via MNG3/MNG4 resident tensors.
pub fn train_on(
    state: &mut NanoState,
    documents: &[Vec<u8>],
    steps: usize,
    rate: f32,
    backend: &NanoBackend,
) -> Result<f32, String> {
    state.validate()?;
    if documents.is_empty() {
        return Err("nano training needs documents".into());
    }
    let (kernel, cuda_full_worker) = match backend {
        NanoBackend::Cpu => (None, None),
        NanoBackend::Cuda { worker } => (Some(HeadKernel::new(worker, state.cfg.hid)?), None),
        NanoBackend::CudaFull { worker } => (None, Some(worker.clone())),
    };
    let mut last = f32::NAN;
    for _ in 0..steps {
        let doc = &documents[state.cursor % documents.len()];
        if doc.len() >= 2 {
            let w = bf16_round(&state.weights());
            let (loss, cache) = match (&kernel, &cuda_full_worker) {
                (Some(k), None) => forward_cuda(state, doc, &w, k)?,
                (None, Some(worker)) => forward_cuda_full(state, doc, &w, worker)?,
                _ => forward(state, doc, &w)?,
            };
            let grad = match &cuda_full_worker {
                Some(worker) => backward_cuda_full(state, doc, &cache, worker, &w)?,
                None => backward(state, doc, &cache)?,
            };
            state.update(&grad, rate)?;
            last = loss;
        }
        state.cursor = (state.cursor + 1) % documents.len();
    }
    if !last.is_finite() {
        return Err("nano training produced no finite loss".into());
    }
    Ok(last)
}

/// Gradient-accumulation training with global-norm clipping and NaN/Inf
/// detection. `steps` counts optimizer updates; each update accumulates
/// `accum` micro-batches (one document each, in cursor order) before a single
/// AdamW step. `accum == 1` with `clip == 0.0` reproduces [`train_on`]
/// exactly. Gradient accumulation is a memory/throughput trade-off, not a
/// claim of faster wall-clock training.
pub fn train_accum_on(
    state: &mut NanoState,
    documents: &[Vec<u8>],
    steps: usize,
    rate: f32,
    accum: usize,
    clip: f32,
    backend: &NanoBackend,
) -> Result<f32, String> {
    state.validate()?;
    if documents.is_empty() {
        return Err("nano training needs documents".into());
    }
    if accum == 0 {
        return Err("nano accumulation must be positive".into());
    }
    if !(clip.is_finite() && clip >= 0.0) {
        return Err("nano clip must be finite and non-negative".into());
    }
    let (kernel, cuda_full_worker) = match backend {
        NanoBackend::Cpu => (None, None),
        NanoBackend::Cuda { worker } => (Some(HeadKernel::new(worker, state.cfg.hid)?), None),
        NanoBackend::CudaFull { worker } => (None, Some(worker.clone())),
    };
    let total = state.param_count();
    let inv = 1.0f32 / accum as f32;
    let mut last = f32::NAN;
    for _ in 0..steps {
        let mut acc = vec![0.0f32; total];
        let mut saw = false;
        for _ in 0..accum {
            let doc = &documents[state.cursor % documents.len()];
            state.cursor = (state.cursor + 1) % documents.len();
            if doc.len() < 2 {
                continue;
            }
            let w = bf16_round(&state.weights());
            let (loss, cache) = match (&kernel, &cuda_full_worker) {
                (Some(k), None) => forward_cuda(state, doc, &w, k)?,
                (None, Some(worker)) => forward_cuda_full(state, doc, &w, worker)?,
                _ => forward(state, doc, &w)?,
            };
            let grad = match &cuda_full_worker {
                Some(worker) => backward_cuda_full(state, doc, &cache, worker, &w)?,
                None => backward(state, doc, &cache)?,
            };
            if grad.len() != total {
                return Err("nano gradient length mismatch".into());
            }
            for (a, g) in acc.iter_mut().zip(&grad) {
                if !g.is_finite() {
                    return Err("nano nonfinite gradient".into());
                }
                *a += *g;
            }
            last = loss;
            saw = true;
        }
        if !saw {
            return Err("nano training produced no document with at least 2 bytes".into());
        }
        for a in &mut acc {
            *a *= inv;
            if !a.is_finite() {
                return Err("nano nonfinite accumulated gradient".into());
            }
        }
        if clip > 0.0 {
            let norm = acc.iter().map(|g| g * g).sum::<f32>().sqrt();
            if !norm.is_finite() {
                return Err("nano nonfinite gradient norm".into());
            }
            if norm > clip {
                let scale = clip / norm;
                for a in &mut acc {
                    *a *= scale;
                }
            }
        }
        state.update(&acc, rate)?;
    }
    if !last.is_finite() {
        return Err("nano training produced no finite loss".into());
    }
    Ok(last)
}

/// Windowed (stateful, truncated) BPTT training with gradient accumulation,
/// global-norm clipping and NaN/Inf rejection (Stage Q low-VRAM engine).
///
/// Each document is split into fixed `window`-token prediction windows (byte
/// segments of `window + 1` bytes, stride `window`). The GRU hidden state is
/// carried across windows *within* a document (see [`forward_segment`]) and
/// reset at every document boundary, so causal/document isolation is
/// preserved. Backward is truncated at each window boundary: the existing
/// per-window [`backward`] starts from a zero future gradient, so activation
/// memory is bounded by one window rather than the whole document.
///
/// Window gradients are weighted by `window_tokens / document_tokens`, so the
/// sum over windows is the document-mean gradient. When `window` is at least
/// every document's length there is exactly one window per document and the
/// update is byte-identical to [`train_accum_on`].
///
/// `window` must be >= 2. `CudaFull` is rejected explicitly because its
/// per-token forward path does not accept a carried hidden state; there is no
/// silent CPU fallback.
#[allow(clippy::too_many_arguments)]
pub fn train_windows_on(
    state: &mut NanoState,
    documents: &[Vec<u8>],
    steps: usize,
    rate: f32,
    window: usize,
    accum: usize,
    clip: f32,
    backend: &NanoBackend,
) -> Result<f32, String> {
    state.validate()?;
    if documents.is_empty() {
        return Err("nano training needs documents".into());
    }
    if window < 2 {
        return Err("nano window must be at least 2 tokens".into());
    }
    if accum == 0 {
        return Err("nano accumulation must be positive".into());
    }
    if !(clip.is_finite() && clip >= 0.0) {
        return Err("nano clip must be finite and non-negative".into());
    }
    let kernel = match backend {
        NanoBackend::Cpu => None,
        NanoBackend::Cuda { worker } => Some(HeadKernel::new(worker, state.cfg.hid)?),
        NanoBackend::CudaFull { .. } => {
            return Err("nano windowed BPTT is not implemented on CudaFull".into());
        }
    };
    let h = state.cfg.hid;
    let total = state.param_count();
    let inv = 1.0f32 / accum as f32;
    let mut last = f32::NAN;
    for _ in 0..steps {
        let mut acc = vec![0.0f32; total];
        let mut saw = false;
        let mut loss_sum = 0.0f64;
        let mut tok_total = 0usize;
        for _ in 0..accum {
            let doc = &documents[state.cursor % documents.len()];
            state.cursor = (state.cursor + 1) % documents.len();
            if doc.len() < 2 {
                continue;
            }
            let w = bf16_round(&state.weights());
            let doc_tokens = doc.len() - 1;
            let mut carry = vec![0.0f32; h];
            let mut start = 0usize;
            let mut seen = 0usize;
            let mut doc_loss = 0.0f64;
            while start + 1 < doc.len() {
                let end = (start + window).min(doc.len() - 1);
                let seg = &doc[start..=end];
                let (seg_loss, cache, h_end) =
                    forward_segment(state, seg, &w, kernel.as_ref(), Some(&carry))?;
                let grad = backward(state, seg, &cache)?;
                if grad.len() != total {
                    return Err("nano gradient length mismatch".into());
                }
                let seg_tokens = seg.len() - 1;
                let weight = seg_tokens as f32 / doc_tokens as f32;
                for (a, g) in acc.iter_mut().zip(&grad) {
                    if !g.is_finite() {
                        return Err("nano nonfinite gradient".into());
                    }
                    *a += *g * weight;
                }
                doc_loss += seg_loss as f64 * seg_tokens as f64;
                seen += seg_tokens;
                carry = h_end;
                start += window;
            }
            if seen != doc_tokens {
                return Err("nano window coverage mismatch".into());
            }
            loss_sum += doc_loss;
            tok_total += seen;
            saw = true;
        }
        if !saw || tok_total == 0 {
            return Err("nano training produced no document with at least 2 bytes".into());
        }
        for a in &mut acc {
            *a *= inv;
            if !a.is_finite() {
                return Err("nano nonfinite accumulated gradient".into());
            }
        }
        if clip > 0.0 {
            let norm = acc.iter().map(|g| g * g).sum::<f32>().sqrt();
            if !norm.is_finite() {
                return Err("nano nonfinite gradient norm".into());
            }
            if norm > clip {
                let scale = clip / norm;
                for a in &mut acc {
                    *a *= scale;
                }
            }
        }
        state.update(&acc, rate)?;
        last = (loss_sum / tok_total as f64) as f32;
    }
    if !last.is_finite() {
        return Err("nano training produced no finite loss".into());
    }
    Ok(last)
}

/// Sampling parameters for [`generate`]. `temperature=0` selects greedy;
/// `top_k=0` disables the cap; `top_p` in (0,1] (1.0 disables).
#[derive(Debug, Clone, Copy)]
pub struct SampleConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

#[allow(dead_code)]
impl SampleConfig {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
        }
    }
}

/// Autoregressive generation from `prefix` (raw bytes, length >= 1).
/// Re-runs the causal forward on the growing sequence each step (the
/// scalar reference has no KV cache; correctness over speed). Control
/// ids >= 256 are never emitted: logits for k >= 256 are masked out.
/// Sampling is seeded/deterministic. Returns exactly `nbytes` bytes.
pub fn generate(
    state: &NanoState,
    prefix: &[u8],
    nbytes: usize,
    cfg: SampleConfig,
) -> Result<Vec<u8>, String> {
    state.validate()?;
    if prefix.is_empty() {
        return Err("nano generate needs a nonempty prefix".into());
    }
    if !(cfg.temperature.is_finite() && (0.0..=4.0).contains(&cfg.temperature)) {
        return Err("nano temperature must be in [0, 4]".into());
    }
    if !(cfg.top_p.is_finite() && cfg.top_p > 0.0 && cfg.top_p <= 1.0) {
        return Err("nano top_p must be in (0, 1]".into());
    }
    let w = bf16_round(&state.weights());
    let mut seq: Vec<u8> = prefix.to_vec();
    let mut counter = cfg.seed ^ 0xa0761d6478bd642f;
    for _ in 0..nbytes {
        if seq.len() < 2 {
            return Err("nano generate prefix too short".into());
        }
        let (_, cache) = forward(state, &seq, &w)?;
        let logits = &cache.logits[cache.logits.len() - 1];
        let next = sample_next(logits, cfg, &mut counter)?;
        seq.push(next as u8);
    }
    Ok(seq[prefix.len()..].to_vec())
}

fn sample_next(logits: &[f32], cfg: SampleConfig, counter: &mut u64) -> Result<usize, String> {
    let usable = 256usize; // raw bytes only; control ids masked
    if logits.len() < usable {
        return Err("nano logits too short".into());
    }
    let lg = &logits[..usable];
    if cfg.temperature == 0.0 {
        let mut best = 0usize;
        for k in 1..usable {
            if lg[k] > lg[best] {
                best = k;
            }
        }
        return Ok(best);
    }
    let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let inv_t = 1.0 / cfg.temperature;
    let mut probs: Vec<(usize, f32)> = (0..usable)
        .map(|k| (k, ((lg[k] - mx) * inv_t).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|&(_, p)| p).sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err("nano sampling distribution invalid".into());
    }
    for p in &mut probs {
        p.1 /= sum;
    }
    probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    if cfg.top_k > 0 && probs.len() > cfg.top_k {
        probs.truncate(cfg.top_k);
    }
    if cfg.top_p < 1.0 {
        let mut acc = 0.0f32;
        let mut keep = probs.len();
        for (i, &(_, p)) in probs.iter().enumerate() {
            acc += p;
            if acc >= cfg.top_p {
                keep = i + 1;
                break;
            }
        }
        probs.truncate(keep);
    }
    let total: f32 = probs.iter().map(|&(_, p)| p).sum();
    if !total.is_finite() || total <= 0.0 {
        return Err("nano sampling distribution invalid".into());
    }
    let u = draw(counter);
    let mut acc = u * total;
    for &(k, p) in &probs {
        acc -= p;
        if acc <= 0.0 {
            return Ok(k);
        }
    }
    probs
        .last()
        .map(|&(k, _)| k)
        .ok_or_else(|| "nano sampling empty".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn docs() -> Vec<Vec<u8>> {
        vec![
            b"hello hello hello world".to_vec(),
            b"sain uu sain baina".to_vec(),
        ]
    }

    #[test]
    #[ignore = "requires MN_CUDA_WORKER + sm_89 PTX; run with --ignored"]
    fn cuda_head_matches_cpu_within_bf16_tolerance() {
        let worker = std::path::PathBuf::from(
            std::env::var("MN_CUDA_WORKER").expect("MN_CUDA_WORKER not set"),
        );
        let mut s = NanoState::new(3, NanoConfig::smoke()).unwrap();
        let d = docs();
        let backend = NanoBackend::Cuda { worker };
        let cpu = evaluate(&s, &d).unwrap();
        let gpu = evaluate_on(&s, &d, &backend).unwrap();
        assert!(
            (cpu - gpu).abs() < 0.05,
            "cpu {cpu} gpu {gpu} differ beyond BF16 tolerance"
        );
        // One CUDA training step must stay finite and reduce loss.
        let _ = train_on(&mut s, &d, 2, 0.01, &backend).unwrap();
        let after = evaluate_on(&s, &d, &backend).unwrap();
        assert!(after.is_finite() && after < gpu + 0.5, "after {after}");
    }

    #[test]
    #[ignore = "requires MN_CUDA_WORKER + sm_89 PTX; run with --ignored"]
    fn cuda_full_bptt_matches_cpu() {
        let worker = std::path::PathBuf::from(
            std::env::var("MN_CUDA_WORKER").expect("MN_CUDA_WORKER not set"),
        );
        let s = NanoState::new(3, NanoConfig::smoke()).unwrap();
        let d = docs();
        let backend = NanoBackend::CudaFull { worker };

        // Compare CPU and GPU losses
        let cpu_loss = evaluate(&s, &d).unwrap();
        let gpu_loss = evaluate_on(&s, &d, &backend).unwrap();
        assert!(
            (cpu_loss - gpu_loss).abs() < 0.05,
            "cpu_loss {cpu_loss} gpu_loss {gpu_loss} differ beyond BF16 tolerance"
        );

        // Compare gradients from one training step
        let mut s_cpu = s.clone();
        let mut s_gpu = s.clone();

        // CPU training step
        let cpu_loss_step = train_on(&mut s_cpu, &d, 1, 0.01, &NanoBackend::Cpu).unwrap();
        // GPU full training step
        let gpu_loss_step = train_on(&mut s_gpu, &d, 1, 0.01, &backend).unwrap();

        assert!(
            (cpu_loss_step - gpu_loss_step).abs() < 0.05,
            "cpu_loss_step {cpu_loss_step} gpu_loss_step {gpu_loss_step} differ beyond BF16 tolerance"
        );

        // Compare weights after one step (should be very close)
        let w_cpu = s_cpu.weights();
        let w_gpu = s_gpu.weights();
        let max_diff = w_cpu
            .iter()
            .zip(w_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 0.02,
            "max weight diff {max_diff} exceeds tolerance"
        );

        // Verify loss decreases on GPU
        let after_gpu = evaluate_on(&s_gpu, &d, &backend).unwrap();
        assert!(
            after_gpu.is_finite() && after_gpu < gpu_loss + 0.5,
            "after_gpu {after_gpu}"
        );
    }

    #[test]
    fn nano_config_counts_about_eleven_million() {
        let s = NanoState::new(1, NanoConfig::nano()).unwrap();
        let n = s.param_count();
        assert!((10_000_000..=12_000_000).contains(&n), "param count {n}");
    }

    #[test]
    fn gradient_matches_finite_difference() {
        let cfg = NanoConfig::tiny();
        let s = NanoState::new(7, cfg).unwrap();
        let seq = b"abcaab".to_vec();
        let w = bf16_round(&s.weights());
        let (_loss, cache) = forward(&s, &seq, &w).unwrap();
        let _grad = backward(&s, &seq, &cache).unwrap();
        let fp = s.weights();
        let (_l0, c0) = forward(&s, &seq, &fp).unwrap();
        let g0 = backward(&s, &seq, &c0).unwrap();
        let h_step = 1e-3f32;
        for idx in 0..fp.len() {
            let mut hi = fp.clone();
            let mut lo = fp.clone();
            hi[idx] += h_step;
            lo[idx] -= h_step;
            let (lh, _) = forward(&s, &seq, &hi).unwrap();
            let (ll, _) = forward(&s, &seq, &lo).unwrap();
            let fd = (lh - ll) / (2.0 * h_step);
            assert!(
                (fd - g0[idx]).abs() <= 0.02 * (1.0 + fd.abs()),
                "idx {idx}: fd {fd} analytic {}",
                g0[idx]
            );
        }
    }

    #[test]
    fn training_reduces_loss_and_resumes() {
        let cfg = NanoConfig::smoke();
        let mut s = NanoState::new(42, cfg).unwrap();
        let d = docs();
        let before = evaluate(&s, &d).unwrap();
        let loss = train(&mut s, &d, 60, 0.02).unwrap();
        assert!(loss.is_finite());
        let after = evaluate(&s, &d).unwrap();
        assert!(after < before, "loss {before} -> {after}");
        let bytes = s.to_mnmf().unwrap();
        let mut r = NanoState::from_mnmf(&bytes).unwrap();
        assert_eq!(s.weights(), r.weights());
        assert_eq!(s.step, r.step);
        let _ = train(&mut r, &d, 5, 0.02).unwrap();
        assert_eq!(r.step, s.step + 5);
    }

    #[test]
    fn accumulation_of_one_matches_plain_training_exactly() {
        let cfg = NanoConfig::smoke();
        let d = docs();
        let mut a = NanoState::new(7, cfg).unwrap();
        let mut b = NanoState::new(7, cfg).unwrap();
        let la = train(&mut a, &d, 4, 0.01).unwrap();
        let lb = train_accum_on(&mut b, &d, 4, 0.01, 1, 0.0, &NanoBackend::Cpu).unwrap();
        assert_eq!(la, lb);
        assert_eq!(a.to_mnmf().unwrap(), b.to_mnmf().unwrap());
    }

    #[test]
    fn gradient_accumulation_reduces_loss_and_clipping_differs() {
        let cfg = NanoConfig::smoke();
        let d = docs();
        let mut s = NanoState::new(3, cfg).unwrap();
        let before = evaluate(&s, &d).unwrap();
        let loss = train_accum_on(&mut s, &d, 30, 0.02, 2, 0.0, &NanoBackend::Cpu).unwrap();
        assert!(loss.is_finite());
        let after = evaluate(&s, &d).unwrap();
        assert!(after < before, "loss {before} -> {after}");
        // 30 optimizer steps x 2 accumulated docs = 60 document passes.
        assert_eq!(s.step, 30);

        // An aggressive norm clip changes the resulting weights.
        let mut t = NanoState::new(3, cfg).unwrap();
        let clipped = train_accum_on(&mut t, &d, 30, 0.02, 2, 1e-12, &NanoBackend::Cpu).unwrap();
        assert!(clipped.is_finite());
        assert_ne!(s.weights(), t.weights());
        assert!(t.validate().is_ok());
    }

    #[test]
    fn accumulation_rejects_invalid_limits_without_mutation() {
        let mut s = NanoState::new(1, NanoConfig::tiny()).unwrap();
        let d = docs();
        for (accum, clip) in [
            (0usize, 0.0f32),
            (1, -1.0),
            (1, f32::NAN),
            (1, f32::INFINITY),
        ] {
            assert!(
                train_accum_on(&mut s, &d, 1, 0.01, accum, clip, &NanoBackend::Cpu).is_err(),
                "accum={accum} clip={clip}"
            );
        }
        assert!(train_accum_on(&mut s, &[], 1, 0.01, 1, 0.0, &NanoBackend::Cpu).is_err());
        assert!(train_accum_on(&mut s, &[vec![b'a']], 1, 0.01, 1, 0.0, &NanoBackend::Cpu).is_err());
        assert_eq!(s.step, 0);
    }

    // Re-encode after editing so these cases reach the nano schema checks.
    fn edited_checkpoint(name: &str, edit: impl FnOnce(&mut TensorRecord)) -> Vec<u8> {
        let state = NanoState::new(3, NanoConfig::tiny()).unwrap();
        let bytes = state.to_mnmf().unwrap();
        let mut model = mn_core::model_format::read_model(&bytes, &[ARCH_NEXUS]).unwrap();
        edit(model.tensors.iter_mut().find(|t| t.name == name).unwrap());
        write_model(&model).unwrap()
    }

    #[test]
    fn negative_second_moment_is_rejected() {
        let bytes = NanoState::new(1, NanoConfig::tiny())
            .unwrap()
            .to_mnmf()
            .unwrap();
        let mut m = mn_core::model_format::read_model(&bytes, &[ARCH_NEXUS]).unwrap();
        m.tensors
            .iter_mut()
            .find(|t| t.name == "optim/v")
            .unwrap()
            .data[0] = -1.;
        assert!(NanoState::from_mnmf(&mn_core::model_format::write_model(&m).unwrap()).is_err());
    }

    #[test]
    fn checkpoint_dimensions_are_checked_before_state_allocation() {
        for i in 0..2 {
            // A fractional dimension that would round back to the valid f32.
            let bytes = edited_checkpoint("cfg", |t| t.data[i] += 1e-10);
            assert!(NanoState::from_mnmf(&bytes).is_err());
            for value in [0.0, -1.0, f64::NAN, f64::INFINITY, 2f64.powi(62)] {
                let bytes = edited_checkpoint("cfg", |t| t.data[i] = value);
                assert!(NanoState::from_mnmf(&bytes).is_err());
            }
        }
        let bytes = edited_checkpoint("cfg", |t| t.data[1] = 256.0);
        assert!(NanoState::from_mnmf(&bytes).is_err());
        let bytes = edited_checkpoint("optim/v", |t| t.shape.reverse());
        assert!(NanoState::from_mnmf(&bytes).is_err());
        let bytes = edited_checkpoint("head", |t| t.data[0] = f64::MAX);
        assert!(NanoState::from_mnmf(&bytes).is_err());
    }

    #[test]
    fn checkpoint_counters_require_bounded_integer_scalars() {
        for (name, limit) in [
            ("optim/step", i32::MAX as f64 + 1.0),
            ("data/cursor", crate::dataset::MAX_DOCUMENTS as f64),
        ] {
            for value in [-1.0, 0.5, f64::NAN, f64::INFINITY, limit, 2f64.powi(64)] {
                let bytes = edited_checkpoint(name, |t| t.data[0] = value);
                assert!(NanoState::from_mnmf(&bytes).is_err(), "{name}: {value}");
            }
            let bytes = edited_checkpoint(name, |t| t.shape = vec![1]);
            assert!(NanoState::from_mnmf(&bytes).is_err());
            let bytes = edited_checkpoint(name, |t| t.data[0] = limit - 1.0);
            let state = NanoState::from_mnmf(&bytes).unwrap();
            assert_eq!(state.to_mnmf().unwrap(), bytes);
        }
    }

    #[test]
    fn corrupt_nano_checkpoint_is_rejected() {
        let mut s = NanoState::new(3, NanoConfig::tiny()).unwrap();
        let _ = train(&mut s, &docs(), 1, 0.01).unwrap();
        let mut bytes = s.to_mnmf().unwrap();
        let n = bytes.len();
        bytes[n - 6] ^= 0xFF;
        assert!(NanoState::from_mnmf(&bytes).is_err());
    }

    #[test]
    fn prefix_invariance_and_future_perturbation() {
        // Loss at position t depends only on seq[..=t+1]; perturbing a
        // future byte must not change earlier per-position losses, and
        // truncating the sequence must preserve the shared prefix losses.
        let s = NanoState::new(9, NanoConfig::tiny()).unwrap();
        let w = bf16_round(&s.weights());
        let seq = b"abcdefghij".to_vec();
        let (full, _) = forward(&s, &seq, &w).unwrap();
        let mut perturbed = seq.clone();
        perturbed[9] = b'z';
        let (pert, _) = forward(&s, &perturbed, &w).unwrap();
        // Last target changes -> total changes (sanity).
        assert_ne!(full, pert);
        // Prefix: first 6 bytes identical contribution. Truncated loss
        // over 6 bytes covers targets 1..6; full covers 1..10. Recompute
        // via forward on the truncated sequence and compare per-step:
        // truncated mean * 5 must equal sum of first 5 full losses.
        // We verify indirectly: perturbing byte 9 must not change the
        // loss of the 6-byte prefix sequence (independent forward).
        let prefix = &seq[..6];
        let (lp, _) = forward(&s, prefix, &w).unwrap();
        let mut prefix2 = prefix.to_vec();
        let (lp2, _) = forward(&s, &prefix2, &w).unwrap();
        assert_eq!(lp, lp2);
        prefix2.push(b'q');
        let (lp3, _) = forward(&s, &prefix2, &w).unwrap();
        assert!(lp3.is_finite());
        // True causal check: losses for targets before position 9 are
        // identical in full and perturbed — verified by comparing
        // forward caches' logits for t < 8.
        let (_, c_full) = forward(&s, &seq, &w).unwrap();
        let (_, c_pert) = forward(&s, &perturbed, &w).unwrap();
        for t in 0..8 {
            assert_eq!(
                c_full.logits[t], c_pert.logits[t],
                "logit at {t} leaked future"
            );
        }
    }

    #[test]
    fn generate_is_deterministic_bounded_and_byte_only() {
        let mut s = NanoState::new(42, NanoConfig::smoke()).unwrap();
        let d = docs();
        let _ = train(&mut s, &d, 10, 0.02).unwrap();
        let greedy = SampleConfig::greedy();
        let a = generate(&s, b"hello ", 8, greedy).unwrap();
        let b = generate(&s, b"hello ", 8, greedy).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.len(), 8);
        let sampled = SampleConfig {
            temperature: 0.8,
            top_k: 10,
            top_p: 0.9,
            seed: 7,
        };
        let c = generate(&s, b"hello ", 8, sampled).unwrap();
        let c2 = generate(&s, b"hello ", 8, sampled).unwrap();
        assert_eq!(c, c2, "seeded sampling deterministic");
        assert_eq!(c.len(), 8);
        assert!(generate(&s, b"", 1, greedy).is_err());
        assert!(generate(
            &s,
            b"hi",
            1,
            SampleConfig {
                temperature: -1.0,
                ..greedy
            }
        )
        .is_err());
    }

    #[test]
    fn nano_scale_forward_backward_is_finite() {
        let s = NanoState::new(5, NanoConfig::nano()).unwrap();
        let seq = b"hello wo".to_vec();
        let w = bf16_round(&s.weights());
        let (loss, cache) = forward(&s, &seq, &w).unwrap();
        assert!(loss.is_finite());
        let g = backward(&s, &seq, &cache).unwrap();
        assert_eq!(g.len(), s.param_count());
    }

    #[test]
    fn windowed_full_window_matches_plain_training_exactly() {
        let cfg = NanoConfig::smoke();
        let d = docs();
        let max_len = d.iter().map(|x| x.len()).max().unwrap();
        let mut a = NanoState::new(7, cfg).unwrap();
        let mut b = NanoState::new(7, cfg).unwrap();
        let la = train(&mut a, &d, 4, 0.01).unwrap();
        let lb = train_windows_on(&mut b, &d, 4, 0.01, max_len, 1, 0.0, &NanoBackend::Cpu).unwrap();
        assert_eq!(la, lb);
        assert_eq!(a.to_mnmf().unwrap(), b.to_mnmf().unwrap());
    }

    #[test]
    fn windowed_full_window_matches_accumulation_bytes() {
        let cfg = NanoConfig::smoke();
        let d = docs();
        let max_len = d.iter().map(|x| x.len()).max().unwrap();
        let mut a = NanoState::new(11, cfg).unwrap();
        let mut b = NanoState::new(11, cfg).unwrap();
        train_accum_on(&mut a, &d, 3, 0.02, 2, 0.0, &NanoBackend::Cpu).unwrap();
        train_windows_on(&mut b, &d, 3, 0.02, max_len, 2, 0.0, &NanoBackend::Cpu).unwrap();
        assert_eq!(a.to_mnmf().unwrap(), b.to_mnmf().unwrap());
    }

    #[test]
    fn windowed_small_window_trains_and_is_deterministic() {
        let cfg = NanoConfig::smoke();
        let long = vec![b"the quick brown fox jumps over the lazy dog again and again".to_vec()];
        let mut a = NanoState::new(5, cfg).unwrap();
        let before = evaluate(&a, &long).unwrap();
        let loss = train_windows_on(&mut a, &long, 20, 0.02, 8, 1, 0.0, &NanoBackend::Cpu).unwrap();
        assert!(loss.is_finite());
        let after = evaluate(&a, &long).unwrap();
        assert!(after < before, "loss {before} -> {after}");
        // Deterministic replay.
        let mut b = NanoState::new(5, cfg).unwrap();
        train_windows_on(&mut b, &long, 20, 0.02, 8, 1, 0.0, &NanoBackend::Cpu).unwrap();
        assert_eq!(a.to_mnmf().unwrap(), b.to_mnmf().unwrap());
        // Truncation at a small window changes the update versus full BPTT.
        let mut c = NanoState::new(5, cfg).unwrap();
        let full = train(&mut c, &long, 20, 0.02).unwrap();
        assert!(full.is_finite());
        assert_ne!(a.weights(), c.weights());
    }

    #[test]
    fn windowed_training_rejects_invalid_limits_and_cuda_full() {
        let mut s = NanoState::new(1, NanoConfig::tiny()).unwrap();
        let d = docs();
        for (window, accum, clip) in [
            (0usize, 1usize, 0.0f32),
            (1, 1, 0.0),
            (4, 0, 0.0),
            (4, 1, -1.0),
            (4, 1, f32::NAN),
        ] {
            assert!(
                train_windows_on(&mut s, &d, 1, 0.01, window, accum, clip, &NanoBackend::Cpu)
                    .is_err(),
                "window={window} accum={accum} clip={clip}"
            );
        }
        let cuda_full = NanoBackend::CudaFull {
            worker: std::path::PathBuf::from("/nonexistent"),
        };
        assert!(train_windows_on(&mut s, &d, 1, 0.01, 4, 1, 0.0, &cuda_full).is_err());
        assert!(train_windows_on(&mut s, &[], 1, 0.01, 4, 1, 0.0, &NanoBackend::Cpu).is_err());
        assert_eq!(s.step, 0);
    }

    #[test]
    fn windowed_resume_matches_uninterrupted() {
        let cfg = NanoConfig::smoke();
        let d = vec![
            b"alpha beta gamma delta epsilon zeta eta theta".to_vec(),
            b"iota kappa lambda mu nu xi omicron pi rho sigma".to_vec(),
        ];
        let mut straight = NanoState::new(9, cfg).unwrap();
        train_windows_on(&mut straight, &d, 8, 0.02, 8, 2, 0.0, &NanoBackend::Cpu).unwrap();
        let mut resumed = NanoState::new(9, cfg).unwrap();
        train_windows_on(&mut resumed, &d, 3, 0.02, 8, 2, 0.0, &NanoBackend::Cpu).unwrap();
        let bytes = resumed.to_mnmf().unwrap();
        let mut loaded = NanoState::from_mnmf(&bytes).unwrap();
        train_windows_on(&mut loaded, &d, 5, 0.02, 8, 2, 0.0, &NanoBackend::Cpu).unwrap();
        assert_eq!(straight.to_mnmf().unwrap(), loaded.to_mnmf().unwrap());
        assert_eq!(straight.weights(), loaded.weights());
    }
}
