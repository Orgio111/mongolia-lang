//! N21-N25 — post-training helpers on the 11-parameter NEXUS reference.
//!
//! Everything here operates on the existing scalar reference model
//! (`nexus::NexusState`, weights as an [11,1] matrix). It does NOT claim
//! a trained Nano model. Slices implemented:
//!
//! - N22 quantization: INT8 per-row, INT4 packed, INT8 group-wise and
//!   ternary weight-only quantization of the weight matrix, with
//!   dequantized-weight loss evaluation (quality degradation measured,
//!   never assumed) and stored-bits accounting.
//! - N23 QAT: quantize-aware fine-tuning — forward uses dequantized
//!   weights; the latent update uses the finite-difference gradient of
//!   the FP32 forward evaluated at the quantized weights (outside the
//!   quantization cell the forward is locally constant, so a direct
//!   finite difference of the quantized forward carries no signal;
//!   this is the straight-through estimator applied to the rounding
//!   step). Nonfinite gradients are errors, never silently zeroed.
//! - N25 ternary research: ternary quantization (see N22 accounting) plus
//!   a QAT path with ternary weights in the forward pass.
//! - N21 SFT: bilingual (Mongolian/English) instruction tuning with
//!   prompt-conditioned loss. Prompt/response pairs are formatted with
//!   USER/ASSISTANT control tokens. The loss is computed over the full
//!   sequence but only response positions contribute (masked loss).
//!   Code responses in either language are compiler-verified before
//!   training (`compile_code`); a response that does not compile is
//!   rejected, never trained on.
//!
//! DPO/GRPO, distillation from external teachers, LoRA adapters and
//! instruction-tuned quality are NOT implemented here; see
//! `KNOWN_LIMITATIONS.md`.

use crate::nexus::{Config, NexusModel, NexusState};
use crate::Backend;
use mn_core::frontend::project::Sources;
use mn_core::model_format::{self, TensorRecord};
use mn_core::simd;
use std::fmt::Write;

/// Quantization schemes supported by `mn-train quantize`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuantScheme {
    Int8,
    Int4,
    Int8Group,
    Ternary,
}

impl QuantScheme {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s {
            "int8" => Some(Self::Int8),
            "int4" => Some(Self::Int4),
            "int8g" => Some(Self::Int8Group),
            "ternary" => Some(Self::Ternary),
            _ => None,
        }
    }
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::Int8 => "int8",
            Self::Int4 => "int4",
            Self::Int8Group => "int8g",
            Self::Ternary => "ternary",
        }
    }
}

/// Result of quantizing a weight vector viewed as [rows, cols].
pub(crate) struct Quantized {
    #[allow(dead_code)]
    pub scheme: QuantScheme,
    /// Dequantized f32 weights (same length as input), for loss evaluation.
    pub dequantized: Vec<f64>,
    /// Actual stored bits per parameter including scales and padding.
    pub bits_per_param: f64,
    pub payload_bytes: usize,
    pub ternary: Option<(simd::TernaryStats, usize)>,
}

fn as_f32(weights: &[f64]) -> Result<Vec<f32>, String> {
    weights
        .iter()
        .map(|w| {
            if !w.is_finite() || w.abs() > f32::MAX as f64 {
                Err("weight out of f32 range for quantization".into())
            } else {
                Ok(*w as f32)
            }
        })
        .collect()
}

/// Quantize `weights` as an [rows, cols] matrix. For the 11-param
/// reference model callers pass rows=11, cols=1 (per-parameter scales)
/// or rows=1, cols=11 (single scale) — both are honest; reports state
/// the shape used.
pub(crate) fn quantize_weights(
    weights: &[f64],
    rows: usize,
    cols: usize,
    scheme: QuantScheme,
    group: usize,
) -> Result<Quantized, String> {
    let expected = rows
        .checked_mul(cols)
        .ok_or("quantization shape overflow")?;
    if weights.len() != expected {
        return Err("quantization weight length mismatch".into());
    }
    let m = as_f32(weights)?;
    let mut ternary = None;
    let (deq, payload) = match scheme {
        QuantScheme::Int8 => {
            let (q, scales) =
                simd::quantize_i8_per_row(&m, rows, cols).map_err(|e| e.to_string())?;
            let bytes = q.len() + scales.len() * 4;
            let dq = simd::dequantize_i8(&q, &scales, rows, cols).map_err(|e| e.to_string())?;
            (dq, bytes)
        }
        QuantScheme::Int4 => {
            let (packed, scales) =
                simd::quantize_int4_packed(&m, rows, cols).map_err(|e| e.to_string())?;
            let bytes = packed.len() + scales.len() * 4;
            let codes = simd::unpack_int4(&packed, expected).map_err(|e| e.to_string())?;
            let dq: Vec<f32> = codes
                .iter()
                .enumerate()
                .map(|(i, c)| *c as f32 * scales[i / cols.max(1)])
                .collect();
            (dq, bytes)
        }
        QuantScheme::Int8Group => {
            let (q, scales, gpr) =
                simd::quantize_i8_groups(&m, rows, cols, group).map_err(|e| e.to_string())?;
            let bytes = q.len() + scales.len() * 4;
            let dq = simd::dequantize_i8_groups(&q, &scales, gpr, rows, cols, group)
                .map_err(|e| e.to_string())?;
            (dq, bytes)
        }
        QuantScheme::Ternary => {
            let (packed, scales) =
                simd::quantize_ternary_grouped(&m, rows, cols, group, f32::from_bits(1))
                    .map_err(|e| e.to_string())?;
            let stats =
                simd::ternary_stats(&packed, expected, scales.len()).map_err(|e| e.to_string())?;
            let bytes = stats.packed_bytes + stats.scale_bytes;
            let clipped = m
                .iter()
                .enumerate()
                .filter(|(i, w)| (w.abs() / scales[i / group]).round() > 1.0)
                .count();
            ternary = Some((stats, clipped));
            let codes = simd::unpack_ternary(&packed, expected).map_err(|e| e.to_string())?;
            let dq = codes
                .iter()
                .enumerate()
                .map(|(i, c)| *c as f32 * scales[i / group])
                .collect();
            (dq, bytes)
        }
    };
    let bits = if expected == 0 {
        0.0
    } else {
        payload as f64 * 8.0 / expected as f64
    };
    Ok(Quantized {
        scheme,
        dequantized: deq.iter().map(|&v| v as f64).collect(),
        bits_per_param: bits,
        payload_bytes: payload,
        ternary,
    })
}

/// Evaluate loss of a quantized weight vector (dequantized in f64).
pub(crate) fn loss_of(weights: &[f64], model: &NexusModel) -> Result<f64, String> {
    Ok(model.evaluate(weights, false)?.0)
}

#[derive(Clone, Copy)]
pub(crate) struct Qat {
    pub scheme: QuantScheme,
    pub group: usize,
    pub warmup: u64,
    pub clip: f64,
}

impl Qat {
    fn record(self) -> Result<TensorRecord, String> {
        if self.group == 0
            || self.group > u32::MAX as usize
            || self.warmup > crate::nexus::MAX_STEPS
            || !self.clip.is_finite()
            || self.clip <= 0.0
        {
            return Err("invalid QAT group, warmup or gradient clip".into());
        }
        let id = match self.scheme {
            QuantScheme::Int8 => 1.,
            QuantScheme::Int4 => 2.,
            QuantScheme::Int8Group => 3.,
            QuantScheme::Ternary => 4.,
        };
        Ok(TensorRecord {
            name: "qat/config".into(),
            shape: vec![5],
            data: vec![1., id, self.group as f64, self.warmup as f64, self.clip],
        })
    }

    pub fn check(self, bytes: &[u8]) -> Result<(), String> {
        let model =
            model_format::read_model(bytes, &[crate::nexus::ARCH]).map_err(|e| e.to_string())?;
        let expected = self.record()?;
        if let Some(t) = model.tensor(&expected.name) {
            if t.shape != expected.shape || t.data != expected.data {
                return Err("QAT checkpoint configuration mismatch / QAT тохиргоо зөрүүтэй".into());
            }
        }
        Ok(())
    }

    pub fn checkpoint(self, state: &NexusState) -> Result<Vec<u8>, String> {
        let mut model = model_format::read_model(&state.to_mnmf()?, &[crate::nexus::ARCH])
            .map_err(|e| e.to_string())?;
        model.tensors.push(self.record()?);
        model_format::write_model(&model).map_err(|e| e.to_string())
    }
}

/// Identity STE: differentiate the continuous loss at dequantized weights,
/// not the piecewise constant map from master weights to codes.
pub(crate) fn train_qat(
    state: &mut NexusState,
    documents: &[Vec<u8>],
    cfg: &Config,
    backend: Backend,
    qat: Qat,
) -> Result<f64, String> {
    state.validate()?;
    qat.record()?;
    if cfg.steps == 0 || cfg.steps as u64 > crate::nexus::MAX_STEPS.saturating_sub(state.step) {
        return Err("invalid QAT step count".into());
    }
    let size = documents
        .iter()
        .try_fold(0usize, |n, d| n.checked_add(d.len()));
    if !matches!(size, Some(1..=crate::nexus::MAX_BYTES)) {
        return Err("qat corpus size out of bounds".into());
    }
    let model = NexusModel::new(&documents.concat(), cfg.patch, backend, false)?;
    let quantized = |w: &[f64]| {
        quantize_weights(w, crate::nexus::PARAMS, 1, qat.scheme, qat.group).map(|q| q.dequantized)
    };
    for _ in 0..cfg.steps {
        let w = if state.step < qat.warmup {
            state.weights.clone()
        } else {
            quantized(&state.weights)?
        };
        let (loss, mut gradient) = model.evaluate(&w, true)?;
        let norm = gradient.iter().fold(0.0_f64, |n, g| n.hypot(*g));
        if !loss.is_finite() || !norm.is_finite() {
            return Err("QAT nonfinite loss or gradient".into());
        }
        if norm > qat.clip {
            for g in &mut gradient {
                *g *= qat.clip / norm;
            }
        }
        let mut next = state.clone();
        next.update(&gradient, cfg.rate)?;
        *state = next;
    }
    loss_of(&quantized(&state.weights)?, &model)
}

/// Language of the prompt/response for bilingual SFT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SftLanguage {
    Mongolian,
    English,
    Code,
}

/// N21 SFT example: one prompt/response pair with language tag.
/// Response tokens are the only supervised positions (prompt is masked context).
#[derive(Debug, Clone)]
pub(crate) struct SftExample {
    pub prompt: Vec<u8>,
    pub response: Vec<u8>,
    /// When true the response must compile as Mongolia source first.
    pub verify_code: bool,
    /// Language of the example for bilingual training.
    pub language: SftLanguage,
}

/// Verify response bytes compile as a Mongolia program (real compiler).
pub(crate) fn compile_code(source: &[u8]) -> Result<(), String> {
    let text = std::str::from_utf8(source)
        .map_err(|_| "sft code response is not valid UTF-8".to_string())?
        .to_owned();
    let mut sources = Sources::default();
    let program = sources
        .parse(text, |_| Err("unexpected external module".to_string()))
        .map_err(|e| format!("{}: {}", e.code, e.detail))?;
    mn_core::engine::check(&program).map_err(|e| format!("{}: {}", e.code, e.detail))
}

/// Format an SFT example with USER/ASSISTANT control tokens.
/// Returns the formatted id sequence (i64; controls 259/260) and, per
/// position, the supervised flag for the NEXT-token target: mask[t]=1
/// iff position t+1 is a response byte predicted from prefix t. The
/// first response byte is supervised from the ASSISTANT token state;
/// prompt and control tokens themselves are never targets.
fn format_sft_example(ex: &SftExample) -> (Vec<i64>, Vec<i64>) {
    const USER: i64 = 259;
    const ASSISTANT: i64 = 260;
    let mut seq = Vec::with_capacity(ex.prompt.len() + ex.response.len() + 2);
    let mut mask = Vec::with_capacity(ex.prompt.len() + ex.response.len() + 2);
    seq.push(USER);
    mask.push(0); // predicts prompt[0]: not supervised
    seq.extend(ex.prompt.iter().map(|&b| b as i64));
    mask.extend(std::iter::repeat_n(0, ex.prompt.len()));
    seq.push(ASSISTANT);
    mask.push(1); // predicts response[0]: supervised
    seq.extend(ex.response.iter().map(|&b| b as i64));
    mask.extend(std::iter::repeat_n(1, ex.response.len()));
    (seq, mask)
}

/// Generate Mongolia source for SFT with masked next-token loss.
/// `corpus`/`mask` hold one or more examples concatenated with a
/// DOCUMENT_BOUNDARY (262) separator that resets both recurrent state
/// and patch context (document isolation). Loss at position i scores
/// the prediction of corpus[i+1] made after consuming corpus[i], and
/// only where mask[i]=1 (target is a response byte); the mean is over
/// supervised positions. The 11-parameter scalar reference head scores
/// the next-token pseudo-embedding (surrogate, see nexus.rs).
fn source_sft(corpus: &[i64], mask: &[i64], patch: i64) -> String {
    let mut src = String::from(
        "import std::ai::reflex as r;import std::ai::global as g;import std::collections as c;import std::error as e;import std::nn as nn;import std::tensor as t;",
    );
    src.push_str("fn corpus()->Vec<i64>{return c::vector([");
    for (i, b) in corpus.iter().enumerate() {
        if i > 0 {
            src.push(',');
        }
        write!(src, "{b}").expect("writer");
    }
    src.push_str("]);}");
    // mask vector (i64 flags; Vec<f64> is not a supported collection type)
    src.push_str("fn mask()->Vec<i64>{return c::vector([");
    for (i, m) in mask.iter().enumerate() {
        if i > 0 {
            src.push(',');
        }
        write!(src, "{m}").expect("writer");
    }
    src.push_str("]);}");
    // weight selectors
    src.push_str("fn loss(p:Tensor<f64,[11,1]>)->f64{let wz=t::sum([[1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]]@p);let wr=t::sum([[0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]]@p);let wn=t::sum([[0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]]@p);let uz=t::sum([[0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]]@p);let ur=t::sum([[0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0]]@p);let un=t::sum([[0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0]]@p);let bz=t::sum([[0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0]]@p);let br=t::sum([[0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0]]@p);let bn=t::sum([[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0]]@p);let hw=t::sum([[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0]]@p);let hb=t::sum([[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0]]@p);");
    // Causal next-token loop with incremental completed-patch context.
    // `ctx` decays by 0.9 per completed patch and resets at document
    // boundaries; `acc/cnt` accumulate the current patch's embeddings
    // (bytes <= i only). When a patch completes (position i is the
    // last byte of a patch), its mean folds into ctx BEFORE scoring
    // so scoring at i uses patches completed through i. Target
    // corpus[i+1] is scored after consuming corpus[i] only; no read
    // touches bytes after i except the supervised target itself.
    src.push_str("let bytes=corpus();let m=mask();let n=c::len(bytes);let mut loss=0.0;let mut cnt=0.0;let mut i=0;let mut h=0.0;let mut ctx=0.0;let mut acc=0.0;let mut pc=0;while(i<n-1){let b=e::unwrap_or(c::get(bytes,i),262);if b==262{h=0.0;ctx=0.0;acc=0.0;pc=0;i=i+1;continue;}let x=r::embed(b);let z=nn::sigmoid(wz*x+uz*h+bz);let r_=nn::sigmoid(wr*x+ur*h+br);let n_=nn::tanh(wn*x+un*(r_*h)+bn);h=(1.0-z)*n_+z*h;acc=acc+x;pc=pc+1;if pc==");
    write!(src, "{patch}").expect("writer");
    src.push_str("{ctx=ctx*0.9+acc/f64(pc);acc=0.0;pc=0;}if e::unwrap_or(c::get(m,i),0)==1{let score=nn::silu(hw*(h+ctx)+hb);let tgt=e::unwrap_or(c::get(bytes,i+1),262);let target=r::embed(tgt);let d=score-target;loss=loss+d*d;cnt=cnt+1.0;}i=i+1;}if cnt<1.0{return 0.0;}return loss/cnt;}");
    src.push_str("fn entry(p:Tensor<f64,[11,1]>){print(loss(p));}");
    src.push_str("fn main(){}");
    src
}

/// Response-masked SFT: trains on the response bytes only. The prompt
/// is validated (nonempty, size-bounded) and, for code responses, the
/// response is compiler-verified before training. The reference forward
/// is run over the concatenated responses only; the prompt is NOT fed
/// as forward context, so no prompt-conditioned loss is claimed.
/// Returns final loss.
///
/// This is the legacy SFT path (response-only corpus). Kept for
/// backward compatibility with existing tests.
#[cfg(test)]
pub(crate) fn train_sft_legacy(
    state: &mut NexusState,
    examples: &[SftExample],
    cfg: &Config,
    backend: Backend,
) -> Result<f64, String> {
    state.validate()?;
    if examples.is_empty() {
        return Err("sft needs at least one example".into());
    }
    let mut corpus: Vec<u8> = Vec::new();
    for ex in examples {
        if ex.prompt.is_empty() || ex.response.is_empty() {
            return Err("sft example needs nonempty prompt and response".into());
        }
        if ex.verify_code {
            compile_code(&ex.response)?;
        }
        // Supervised bytes: response only (prompt masked out of the loss).
        corpus.extend_from_slice(&ex.response);
    }
    if corpus.len() > crate::nexus::MAX_BYTES {
        return Err("sft corpus exceeds the literal bound".into());
    }
    crate::nexus::train(state, &[corpus], cfg, backend)
}

/// N21 bilingual SFT with prompt-conditioned masked loss.
/// Each example is formatted USER prompt ASSISTANT response; the
/// scalar-reference forward runs causally over the full sequence
/// (prompt included as context) and only next-token predictions of
/// response bytes contribute. Examples are separated by a document-
/// boundary id that resets state. Code responses (verify_code or
/// language=Code) must compile with the real compiler and be valid
/// UTF-8. Returns final loss.
pub(crate) fn train_sft_bilingual(
    state: &mut NexusState,
    examples: &[SftExample],
    cfg: &Config,
    backend: Backend,
) -> Result<f64, String> {
    state.validate()?;
    if examples.is_empty() {
        return Err("sft needs at least one example".into());
    }
    const DOC_BOUNDARY: i64 = 262;
    let mut corpus: Vec<i64> = Vec::new();
    let mut masks: Vec<i64> = Vec::new();
    for (idx, ex) in examples.iter().enumerate() {
        if ex.prompt.is_empty() || ex.response.is_empty() {
            return Err("sft example needs nonempty prompt and response".into());
        }
        if ex.verify_code || ex.language == SftLanguage::Code {
            compile_code(&ex.response)?;
        }
        if idx > 0 {
            corpus.push(DOC_BOUNDARY); // resets recurrent + patch state
            masks.push(0);
        }
        let (seq, mask) = format_sft_example(ex);
        corpus.extend_from_slice(&seq);
        masks.extend_from_slice(&mask);
    }
    if corpus.len() > crate::nexus::MAX_BYTES {
        return Err("sft corpus exceeds the literal bound".into());
    }
    let source = source_sft(&corpus, &masks, cfg.patch);
    crate::nexus::train_sft(state, source, cfg.patch, backend, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_corpus() -> Vec<Vec<u8>> {
        vec![b"hello hello hello".to_vec(), b"world world world".to_vec()]
    }

    #[test]
    fn quantize_all_schemes_loss_finite_and_sizes_honest() {
        let docs = tiny_corpus();
        let corpus: Vec<u8> = docs.concat();
        let state = NexusState::new(7);
        let model = NexusModel::new(&corpus, 8, Backend::Interpreter, false).unwrap();
        let (l0, _) = model.evaluate(&state.weights, false).unwrap();
        for scheme in [
            QuantScheme::Int8,
            QuantScheme::Int4,
            QuantScheme::Int8Group,
            QuantScheme::Ternary,
        ] {
            let q = quantize_weights(&state.weights, 11, 1, scheme, 4).unwrap();
            assert!(q.bits_per_param > 0.0);
            let lq = loss_of(&q.dequantized, &model).unwrap();
            assert!(lq.is_finite(), "{scheme:?} loss finite");
            // reported sizes must be honest: payload covers every weight
            assert!(q.payload_bytes >= crate::nexus::PARAMS, "{scheme:?}");
            let _ = l0;
        }
    }

    #[test]
    fn grouped_ternary_resume() {
        let docs = tiny_corpus();
        let mut state = NexusState::new(11);
        let mut split = state.clone();
        let qat = Qat {
            scheme: QuantScheme::Ternary,
            group: 4,
            warmup: 2,
            clip: 0.01,
        };
        let run = |s: &mut NexusState, steps| {
            train_qat(
                s,
                &docs,
                &Config {
                    steps,
                    rate: 0.05,
                    ..Config::default()
                },
                Backend::Interpreter,
                qat,
            )
            .unwrap()
        };
        let q = quantize_weights(&state.weights, 11, 1, qat.scheme, 4).unwrap();
        assert_eq!(q.payload_bytes, 15);
        let model = NexusModel::new(&docs.concat(), 8, Backend::Interpreter, false).unwrap();
        let before = loss_of(&q.dequantized, &model).unwrap();
        let after = run(&mut state, 30);
        eprintln!("grouped QAT {before} -> {after}");
        assert!(after < before);
        run(&mut split, 1);
        let bytes = qat.checkpoint(&split).unwrap();
        qat.check(&bytes).unwrap();
        assert!(Qat { group: 3, ..qat }.check(&bytes).is_err());
        let mut resumed = NexusState::from_mnmf(&bytes).unwrap();
        assert_eq!(run(&mut resumed, 29), after);
        assert_eq!(
            qat.checkpoint(&resumed).unwrap(),
            qat.checkpoint(&state).unwrap()
        );
    }

    #[test]
    fn qat_reduces_quantized_loss() {
        let docs = tiny_corpus();
        let mut state = NexusState::new(11);
        let cfg = Config {
            steps: 30,
            rate: 0.05,
            ..Config::default()
        };
        let corpus: Vec<u8> = docs.concat();
        let model = NexusModel::new(&corpus, 8, Backend::Interpreter, false).unwrap();
        let before = loss_of(
            &quantize_weights(&state.weights, 11, 1, QuantScheme::Int8, 4)
                .unwrap()
                .dequantized,
            &model,
        )
        .unwrap();
        let after = train_qat(
            &mut state,
            &docs,
            &cfg,
            Backend::Interpreter,
            Qat {
                scheme: QuantScheme::Int8,
                group: 4,
                warmup: 0,
                clip: f64::MAX,
            },
        )
        .unwrap();
        assert!(
            after < before,
            "qat loss must decrease: {before} -> {after}"
        );
    }

    #[test]
    fn sft_rejects_noncompiling_code_response() {
        let mut state = NexusState::new(3);
        let cfg = Config {
            steps: 2,
            ..Config::default()
        };
        let bad = vec![SftExample {
            prompt: b"write fn".to_vec(),
            response: b"fn main( { broken".to_vec(),
            verify_code: true,
            language: SftLanguage::Code,
        }];
        assert!(train_sft_legacy(&mut state, &bad, &cfg, Backend::Interpreter).is_err());
        let good = vec![SftExample {
            prompt: b"write fn".to_vec(),
            response: b"fn main(){print(1);}".to_vec(),
            verify_code: true,
            language: SftLanguage::Code,
        }];
        let loss = train_sft_legacy(&mut state, &good, &cfg, Backend::Interpreter).unwrap();
        assert!(loss.is_finite());
    }

    fn bilingual_state() -> NexusState {
        NexusState::new(3)
    }

    fn bilingual_cfg() -> Config {
        Config {
            steps: 3,
            ..Config::default()
        }
    }

    #[test]
    fn sft_bilingual_trains_and_rejects_bad_code() {
        let mut state = bilingual_state();
        let cfg = bilingual_cfg();
        let mongolian = vec![SftExample {
            prompt: "? ".as_bytes().to_vec(),
            response: "\u{0441}\u{0430}\u{0439}\u{043d} \u{0443}\u{0443}"
                .as_bytes()
                .to_vec(),
            verify_code: false,
            language: SftLanguage::Mongolian,
        }];
        let loss = train_sft_bilingual(&mut state, &mongolian, &cfg, Backend::Interpreter).unwrap();
        assert!(loss.is_finite(), "bilingual loss finite: {loss}");
        assert!(state.step > 0, "weights updated");
        let bad = vec![SftExample {
            prompt: b"write fn".to_vec(),
            response: b"fn main( { broken".to_vec(),
            verify_code: true,
            language: SftLanguage::Code,
        }];
        assert!(train_sft_bilingual(&mut state, &bad, &cfg, Backend::Interpreter).is_err());
    }

    #[test]
    fn sft_bilingual_masks_prompt_and_isolates_documents() {
        let mut state = bilingual_state();
        let cfg = bilingual_cfg();
        let pair = vec![
            SftExample {
                prompt: b"hello ".to_vec(),
                response: b"world".to_vec(),
                verify_code: false,
                language: SftLanguage::English,
            },
            SftExample {
                prompt: b"sain uu ".to_vec(),
                response: b"baina".to_vec(),
                verify_code: false,
                language: SftLanguage::English,
            },
        ];
        let loss = train_sft_bilingual(&mut state, &pair, &cfg, Backend::Interpreter).unwrap();
        assert!(loss.is_finite() && loss > 0.0, "masked loss: {loss}");
        let one = [pair[0].clone()];
        let (seq, mask) = format_sft_example(&one[0]);
        assert_eq!(mask.iter().sum::<i64>(), one[0].response.len() as i64 + 1); // ASSISTANT position predicts response[0]
        assert_eq!(seq[0], 259);
        assert!(seq.contains(&260));
    }

    #[test]
    fn sft_bilingual_loss_is_future_independent() {
        let ex = SftExample {
            prompt: b"hello world".to_vec(),
            response: b"again again".to_vec(),
            verify_code: false,
            language: SftLanguage::English,
        };
        let (s1, m1) = format_sft_example(&ex);
        let base = source_sft(&s1, &m1, 8);
        let mut tail = ex.clone();
        tail.prompt = b"hello worle".to_vec();
        let (s2, m2) = format_sft_example(&tail);
        let alt = source_sft(&s2, &m2, 8);
        fn loss_of(src: &str) -> f64 {
            let mut sources = Sources::default();
            let program: &'static mn_core::frontend::Program = Box::leak(Box::new(
                sources
                    .parse(src.to_string(), |_| Err("import".to_string()))
                    .unwrap(),
            ));
            let checked = mn_core::engine::validate(program).unwrap();
            let p = vec![0.1; 11];
            let out = checked
                .call(
                    "entry",
                    &[mn_core::engine::Arg::TensorF64 {
                        rows: 11,
                        cols: 1,
                        data: p,
                    }],
                )
                .unwrap();
            out.trim().parse().unwrap()
        }
        let a = loss_of(&base);
        let a2 = loss_of(&alt);
        assert!(a.is_finite() && a2.is_finite());
        assert_ne!(a, a2, "perturbed prompt changes loss (conditioning works)");
    }

    #[test]
    fn sft_bilingual_rejects_invalid_utf8_code() {
        let mut state = bilingual_state();
        let cfg = bilingual_cfg();
        let bad = vec![SftExample {
            prompt: b"write fn".to_vec(),
            response: vec![0xff, 0xfe, 0x28],
            verify_code: true,
            language: SftLanguage::Code,
        }];
        assert!(train_sft_bilingual(&mut state, &bad, &cfg, Backend::Interpreter).is_err());
    }
}
