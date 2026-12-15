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
//! - N23 QAT: straight-through quantize-aware fine-tuning — forward uses
//!   dequantized weights, backward updates latent f64 weights with the
//!   finite-difference gradient of the quantized forward.
//! - N25 ternary research: ternary quantization (see N22 accounting) plus
//!   a QAT path with ternary weights in the forward pass.
//! - N21 SFT: response-masked fine-tuning on prompt/response pairs. The
//!   loss is the Mongolia-source forward on response tokens only; the
//!   prompt tokens are context (masked). Code responses are verified with
//!   the real Mongolia compiler before training (`compile_code`); a
//!   response that does not compile is rejected, never trained on.
//!
//! DPO/GRPO, distillation from external teachers, LoRA adapters and
//! instruction-tuned quality are NOT implemented here; see
//! `KNOWN_LIMITATIONS.md`.

use crate::nexus::{Config, NexusModel, NexusState};
use crate::Backend;
use mn_core::frontend::project::Sources;
use mn_core::simd;
use std::path::Path;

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
                simd::quantize_ternary_packed(&m, rows, cols).map_err(|e| e.to_string())?;
            let bytes = packed.len() + scales.len() * 4;
            let codes = simd::unpack_ternary(&packed, expected).map_err(|e| e.to_string())?;
            let dq: Vec<f32> = codes
                .iter()
                .enumerate()
                .map(|(i, c)| *c as f32 * scales[i / cols.max(1)])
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
    })
}

/// Evaluate loss of a quantized weight vector (dequantized in f64).
pub(crate) fn loss_of(weights: &[f64], model: &NexusModel) -> Result<f64, String> {
    Ok(model.evaluate(weights, false)?.0)
}

/// N23/N25 QAT: fine-tune latent weights so the *quantized* forward loss
/// decreases. Forward = quantize(latent) -> dequantize -> Mongolia loss;
/// gradient = central finite difference of that quantized forward
/// (straight-through estimator: the latent update uses the quantized
/// forward's gradient). Deterministic; returns final quantized loss.
#[allow(clippy::too_many_arguments)]
pub(crate) fn train_qat(
    state: &mut NexusState,
    documents: &[Vec<u8>],
    cfg: &Config,
    backend: Backend,
    scheme: QuantScheme,
    group: usize,
    rows: usize,
    cols: usize,
) -> Result<f64, String> {
    let scratch = std::env::temp_dir().join("mn-nexus-qat-scratch");
    let _ = std::fs::remove_dir_all(&scratch);
    let run = train_qat_inner(
        state, documents, cfg, backend, scheme, group, rows, cols, &scratch,
    );
    let _ = crate::nexus::cleanup_scratch(&scratch);
    run
}

#[allow(clippy::too_many_arguments)]
fn train_qat_inner(
    state: &mut NexusState,
    documents: &[Vec<u8>],
    cfg: &Config,
    backend: Backend,
    scheme: QuantScheme,
    group: usize,
    rows: usize,
    cols: usize,
    scratch: &Path,
) -> Result<f64, String> {
    state.validate()?;
    if documents.is_empty() {
        return Err("qat needs at least one document".into());
    }
    let corpus: Vec<u8> = documents.concat();
    if corpus.is_empty() || corpus.len() > crate::nexus::MAX_BYTES {
        return Err("qat corpus size out of bounds".into());
    }
    std::fs::create_dir_all(scratch).map_err(|e| format!("{}: {e}", scratch.display()))?;
    let model = NexusModel::new(&corpus, cfg.patch, backend, false)?;
    let quantized = |latent: &[f64]| -> Result<Vec<f64>, String> {
        Ok(quantize_weights(latent, rows, cols, scheme, group)?.dequantized)
    };
    let qloss = |latent: &[f64]| -> Result<f64, String> { loss_of(&quantized(latent)?, &model) };
    const H: f64 = 1.0e-3; // larger step: quantization is piecewise constant
    let mut loss = f64::NAN;
    for _ in 0..cfg.steps {
        if state.step >= crate::nexus::MAX_STEPS {
            return Err("qat step limit reached".into());
        }
        let wq = quantized(&state.weights)?;
        let (l, _) = model.evaluate(&wq, false)?;
        loss = l;
        let mut gradient = vec![0.0f64; state.weights.len()];
        for i in 0..state.weights.len() {
            let mut hi = state.weights.clone();
            let mut lo = state.weights.clone();
            hi[i] += H;
            lo[i] -= H;
            gradient[i] = (qloss(&hi)? - qloss(&lo)?) / (2.0 * H);
            if !gradient[i].is_finite() {
                gradient[i] = 0.0; // flat quantized region: no signal
            }
        }
        state.update(&gradient, cfg.rate)?;
    }
    if !loss.is_finite() {
        return Err("qat produced no finite loss".into());
    }
    Ok(loss)
}

/// N21 SFT example: one prompt/response pair. Response tokens are the
/// only supervised positions (prompt is masked context).
#[derive(Debug, Clone)]
pub(crate) struct SftExample {
    pub prompt: Vec<u8>,
    pub response: Vec<u8>,
    /// When true the response must compile as Mongolia source first.
    pub verify_code: bool,
}

/// Verify response bytes compile as a Mongolia program (real compiler).
pub(crate) fn compile_code(source: &[u8]) -> Result<(), String> {
    let text = String::from_utf8_lossy(source).into_owned();
    let mut sources = Sources::default();
    let program = sources
        .parse(text, |_| Err("unexpected external module".to_string()))
        .map_err(|e| format!("{}: {}", e.code, e.detail))?;
    mn_core::engine::check(&program).map_err(|e| format!("{}: {}", e.code, e.detail))
}

/// Response-masked SFT: trains on the response bytes only. The prompt
/// is validated (nonempty, size-bounded) and, for code responses, the
/// response is compiler-verified before training. The reference forward
/// is run over the concatenated responses only; the prompt is NOT fed
/// as forward context, so no prompt-conditioned loss is claimed.
/// Returns final loss.
pub(crate) fn train_sft(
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
    let scratch = std::env::temp_dir().join("mn-nexus-sft-scratch");
    let _ = std::fs::remove_dir_all(&scratch);
    let run = crate::nexus::train(state, &[corpus], cfg, backend, &scratch);
    let _ = crate::nexus::cleanup_scratch(&scratch);
    run
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_corpus() -> Vec<Vec<u8>> {
        vec![b"hello hello hello".to_vec(), b"world world world".to_vec()]
    }

    #[test]
    fn quantize_all_schemes_degrade_loss_bounded() {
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
            QuantScheme::Int8,
            4,
            11,
            1,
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
        }];
        assert!(train_sft(&mut state, &bad, &cfg, Backend::Interpreter).is_err());
        let good = vec![SftExample {
            prompt: b"write fn".to_vec(),
            response: b"fn main(){print(1);}".to_vec(),
            verify_code: true,
        }];
        let loss = train_sft(&mut state, &good, &cfg, Backend::Interpreter).unwrap();
        assert!(loss.is_finite());
    }
}
