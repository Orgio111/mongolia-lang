//! Memory-aware training planner and adaptive hardware scheduler.
//!
//! This module performs *planning only*. It reads detected hardware
//! capabilities (via [`mn_core::hardware`]), computes parameter, optimizer and
//! activation memory from the actual Nano layout, and produces an explicit
//! execution plan: backend, precision, micro-batch, gradient accumulation,
//! sequence length and activation checkpointing.
//!
//! It never executes training and never reports throughput it did not
//! measure: a per-step duration is emitted only when the caller supplies an
//! assumed effective TFLOP/s. Feasibility here means *memory admission* under
//! the chosen budget, not a claim that a model trains to convergence.
//!
//! Decisions are always explicit. A GPU is used only when it was detected and
//! the static training state fits the free VRAM. A requested backend that
//! cannot be honoured is a hard error, never a silent CPU fallback. Every
//! automatic switch is recorded in the plan's `reason`/`warnings`.

use crate::dataset::MAX_DOCUMENT_BYTES;
use crate::nano::{NanoConfig, VOCAB};
use mn_core::hardware::{CpuFeatures, HardwareProfile};
use std::time::Duration;

pub const MIB: u128 = 1 << 20;
/// Dataset, checkpoint metadata, allocator and runtime slack.
const RESERVE: u128 = 64 * MIB;
/// Activation-checkpoint segment length used by the storage model.
const CHECKPOINT_SEGMENT: u128 = 64;

/// Numeric precision used for the forward/backward pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Fp32,
    Bf16,
    Fp16,
    /// 2-bit packed ternary weights. Storage-only savings; packed *compute*
    /// is not implied unless a verified kernel exists.
    Ternary,
}

impl Precision {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s {
            "fp32" => Some(Self::Fp32),
            "bf16" => Some(Self::Bf16),
            "fp16" => Some(Self::Fp16),
            "ternary" => Some(Self::Ternary),
            _ => None,
        }
    }
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
            Self::Ternary => "ternary",
        }
    }
    /// Storage bytes per 256 weights: FP32 4 B, BF16/FP16 2 B, ternary
    /// 2-bit codes (64 B) plus one FP32 group scale per 128 weights (8 B).
    fn units_per_256(self) -> u128 {
        match self {
            Self::Fp32 => 4 * 256,
            Self::Bf16 | Self::Fp16 => 2 * 256,
            Self::Ternary => 72,
        }
    }
}

/// Requested execution backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendPref {
    Auto,
    Cpu,
    Gpu,
}

impl BackendPref {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(Self::Auto),
            "cpu" => Some(Self::Cpu),
            "gpu" | "cuda" => Some(Self::Gpu),
            _ => None,
        }
    }
}

/// Resolved execution backend (never silently substituted).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecBackend {
    Cpu,
    Gpu,
}

impl ExecBackend {
    fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
        }
    }
}

/// Model architecture to plan for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arch {
    /// Exact Nano layout; parameter count is counted, not estimated.
    Nano(NanoConfig),
    /// Nominal parameter budget with a single-layer width proxy for activations.
    Nominal(u128),
}

/// Detected GPU facts (from `nvidia-smi`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gpu {
    pub name: String,
    pub major: u32,
    pub minor: u32,
    pub total_bytes: u128,
    pub free_bytes: u128,
    pub cuda: bool,
}

/// Host + device capabilities the scheduler reasons over.
#[derive(Clone, Debug, PartialEq)]
pub struct Caps {
    pub host_bytes: u128,
    pub cores: usize,
    pub features: CpuFeatures,
    pub gpu: Option<Gpu>,
}

impl Caps {
    fn host_budget(&self) -> u128 {
        // Never plan into swap: use three quarters of available host memory.
        self.host_bytes / 4 * 3
    }
}

/// A training (or inference) request.
pub struct Request {
    pub arch: Arch,
    pub sequence: usize,
    pub batch_tokens: u128,
    /// `None` selects a precision from detected capabilities.
    pub precision: Option<Precision>,
    pub backend: BackendPref,
    pub training: bool,
    /// Optional caller-supplied memory cap (MiB already converted to bytes).
    pub budget_cap: Option<u128>,
    /// Assumed effective TFLOP/s for an optional duration estimate.
    pub assume_tflops: Option<f64>,
}

/// An explicit, inspectable execution plan.
#[derive(Clone, Debug)]
pub struct Plan {
    pub profile: String,
    pub nominal: bool,
    pub parameters: u128,
    pub precision: Precision,
    pub backend: ExecBackend,
    pub reason: String,
    pub training: bool,
    pub sequence: u128,
    pub batch_tokens: u128,
    pub micro_batch: u128,
    pub accumulation: u128,
    pub effective_tokens: u128,
    pub checkpointing: bool,
    pub weights_bytes: u128,
    pub master_bytes: u128,
    pub grad_bytes: u128,
    pub adam_bytes: u128,
    pub static_bytes: u128,
    pub activation_bytes: u128,
    pub peak_bytes: u128,
    pub budget_bytes: u128,
    pub flops_per_step: u128,
    pub est_seconds_per_step: Option<f64>,
    pub warnings: Vec<String>,
}

fn parse_cc(s: &str) -> (u32, u32) {
    let mut it = s.trim().split('.');
    let major = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
    let minor = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
    (major, minor)
}

/// Build [`Caps`] from a detected profile plus measured host availability.
pub fn caps_from_profile(profile: &HardwareProfile, host_bytes: u128) -> Caps {
    let gpu = profile
        .gpu
        .as_ref()
        .map(|(name, cc, total, free, _driver)| {
            let (major, minor) = parse_cc(cc);
            Gpu {
                name: name.clone(),
                major,
                minor,
                total_bytes: u128::from(*total) * MIB,
                free_bytes: u128::from(*free) * MIB,
                cuda: profile.nvcc_present,
            }
        });
    Caps {
        host_bytes,
        cores: profile.logical_cores,
        features: profile.features,
        gpu,
    }
}

/// Detect this host's capabilities. `nvidia-smi`/`/proc` absence is reported,
/// never invented.
pub fn detect_caps() -> Result<Caps, String> {
    let profile = mn_core::hardware::detect(Duration::from_secs(5));
    let host = crate::budget::available()?;
    Ok(caps_from_profile(&profile, host))
}

fn checked_mul(a: u128, b: u128, what: &str) -> Result<u128, String> {
    a.checked_mul(b).ok_or_else(|| format!("{what} overflow"))
}

fn checked_add(a: u128, b: u128, what: &str) -> Result<u128, String> {
    a.checked_add(b).ok_or_else(|| format!("{what} overflow"))
}

/// Integer square root (floor) via the standard bit-pair algorithm.
fn isqrt(x: u128) -> u128 {
    if x < 2 {
        return x;
    }
    let mut n = x;
    let mut r = 0u128;
    let mut bit = 1u128 << 126;
    while bit > n {
        bit >>= 2;
    }
    while bit != 0 {
        if n >= r + bit {
            n -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    r
}

fn ceil_sqrt(x: u128) -> u128 {
    let r = isqrt(x);
    if r.checked_mul(r).is_none_or(|s| s < x) {
        r + 1
    } else {
        r
    }
}

/// Exact Nano parameter count from the runtime layout.
fn nano_params(cfg: NanoConfig) -> Result<u128, String> {
    let e = u128::try_from(cfg.emb).map_err(|_| "nano emb exceeds u128")?;
    let h = u128::try_from(cfg.hid).map_err(|_| "nano hid exceeds u128")?;
    if e == 0 || h == 0 {
        return Err("invalid nano dimension".into());
    }
    let eh = checked_add(e, h, "nano width")?;
    let eh1 = checked_add(eh, 1, "nano width")?;
    let vocab = VOCAB as u128;
    let head = checked_mul(vocab, eh1, "nano head")?;
    let gru = checked_mul(checked_mul(3, h, "nano gru")?, eh1, "nano gru")?;
    checked_add(head, gru, "nano parameters")
}

fn arch_dims(arch: Arch) -> Result<(u128, u128, u128, bool), String> {
    match arch {
        Arch::Nano(cfg) => Ok((nano_params(cfg)?, cfg.emb as u128, cfg.hid as u128, false)),
        Arch::Nominal(p) => {
            if p == 0 {
                return Err("nominal parameter count must be positive".into());
            }
            let h = ceil_sqrt(p / 3);
            Ok((p, h, h, true))
        }
    }
}

/// Activation bytes per token, matching the FP32 cache in `nano.rs`:
/// embedding + 5 hidden vectors + logits, doubled for scratch, plus headers.
fn per_token_bytes(e: u128, h: u128) -> Result<u128, String> {
    let hidden = checked_add(
        e,
        checked_mul(5, h, "activation width")?,
        "activation width",
    )?;
    let hidden = checked_add(hidden, VOCAB as u128, "activation width")?;
    let bytes = checked_mul(hidden, 8, "activation size")?;
    checked_add(bytes, 512, "activation size")
}

/// Storage bytes per parameter, split into weights/master/grad/AdamW moments.
fn static_bytes(
    p: u128,
    precision: Precision,
    training: bool,
) -> Result<(u128, u128, u128, u128), String> {
    let weights = p
        .checked_mul(precision.units_per_256())
        .map(|x| x.div_ceil(256))
        .ok_or("parameter size overflow")?;
    if !training {
        return Ok((weights, 0, 0, 0));
    }
    let master = if precision == Precision::Fp32 {
        0
    } else {
        checked_mul(p, 4, "master weight size")?
    };
    let grad = checked_mul(p, 4, "gradient size")?;
    let adam = checked_mul(p, 8, "optimizer size")?;
    Ok((weights, master, grad, adam))
}

fn activation_bytes(
    micro_tokens: u128,
    per_token: u128,
    checkpointing: bool,
) -> Result<u128, String> {
    if !checkpointing {
        return checked_mul(micro_tokens, per_token, "activation size");
    }
    let segments = micro_tokens.div_ceil(CHECKPOINT_SEGMENT);
    let stored = checked_mul(segments, per_token, "activation size")?;
    let window = checked_mul(CHECKPOINT_SEGMENT, per_token, "activation size")?;
    checked_add(stored, window, "activation size")
}

struct Sizing {
    micro_batch: u128,
    accumulation: u128,
    checkpointing: bool,
    activation: u128,
}

fn size_microbatch(
    remaining: u128,
    per_token: u128,
    sequence: u128,
    batch_tokens: u128,
) -> Result<Sizing, String> {
    // Largest micro-batch (in sequences) that still covers the global tokens.
    let cap = batch_tokens.div_ceil(sequence).max(1);
    let max_micro_tokens = remaining / per_token;
    let no_ckpt = (max_micro_tokens / sequence).min(cap);
    if no_ckpt >= 1 {
        let micro_tokens = no_ckpt * sequence;
        return Ok(Sizing {
            micro_batch: no_ckpt,
            accumulation: batch_tokens.div_ceil(micro_tokens),
            checkpointing: false,
            activation: activation_bytes(micro_tokens, per_token, false)?,
        });
    }
    // Activation checkpointing stores one state per segment plus one window.
    let window = CHECKPOINT_SEGMENT * per_token;
    if remaining > window {
        let slots = (remaining - window) / per_token;
        let max_micro_tokens = slots * CHECKPOINT_SEGMENT;
        let ckpt = (max_micro_tokens / sequence).min(cap);
        if ckpt >= 1 {
            let micro_tokens = ckpt * sequence;
            return Ok(Sizing {
                micro_batch: ckpt,
                accumulation: batch_tokens.div_ceil(micro_tokens),
                checkpointing: true,
                activation: activation_bytes(micro_tokens, per_token, true)?,
            });
        }
    }
    Err(format!(
        "no micro-batch with sequence {sequence} fits: need at least {} MiB, {} MiB available",
        activation_bytes(sequence, per_token, true)?.div_ceil(MIB),
        remaining.div_ceil(MIB)
    ))
}

fn gpu_precision(g: &Gpu) -> (Precision, String) {
    if g.major >= 8 {
        (
            Precision::Bf16,
            format!(
                "auto: {} (compute {}.{}) supports BF16 Tensor Cores",
                g.name, g.major, g.minor
            ),
        )
    } else if g.major >= 7 {
        (
            Precision::Fp16,
            format!(
                "auto: {} (compute {}.{}) uses FP16; loss scaling required",
                g.name, g.major, g.minor
            ),
        )
    } else {
        (
            Precision::Fp32,
            format!(
                "auto: {} compute {}.{} below 7.0; FP32 selected",
                g.name, g.major, g.minor
            ),
        )
    }
}

fn static_total_of(p: u128, precision: Precision, training: bool) -> Result<u128, String> {
    let (w, m, g, a) = static_bytes(p, precision, training)?;
    let total = checked_add(w, m, "static size")?;
    let total = checked_add(total, g, "static size")?;
    checked_add(total, a, "static size")
}

/// Resolve precision and backend together so they never disagree (e.g. a CPU
/// target must not silently inherit a GPU-only BF16 choice).
fn resolve_auto(
    caps: &Caps,
    req: &Request,
    parameters: u128,
) -> Result<(Precision, ExecBackend, u128, String), String> {
    let cap = req.budget_cap.unwrap_or(u128::MAX);
    match req.backend {
        BackendPref::Cpu => {
            let budget = caps.host_budget().min(cap);
            Ok((
                Precision::Fp32,
                ExecBackend::Cpu,
                budget,
                "backend explicitly requested: CPU; auto: CPU FP32".into(),
            ))
        }
        BackendPref::Gpu => {
            let g = caps
                .gpu
                .as_ref()
                .ok_or("GPU backend requested but no CUDA GPU was detected")?;
            let (precision, prec_reason) = gpu_precision(g);
            let static_total = static_total_of(parameters, precision, req.training)?;
            let budget = g.free_bytes.min(cap);
            let need = checked_add(static_total, RESERVE, "static size")?;
            if need > budget {
                return Err(format!(
                    "GPU backend requested but static state {} MiB + reserve exceeds budget {} MiB \
                     (free VRAM {} MiB); reduce parameters/precision or request --backend cpu",
                    static_total.div_ceil(MIB),
                    budget.div_ceil(MIB),
                    g.free_bytes.div_ceil(MIB)
                ));
            }
            Ok((
                precision,
                ExecBackend::Gpu,
                budget,
                format!(
                    "backend explicitly requested: GPU ({} MiB free); {prec_reason}",
                    g.free_bytes.div_ceil(MIB)
                ),
            ))
        }
        BackendPref::Auto => {
            if let Some(g) = &caps.gpu {
                let (precision, prec_reason) = gpu_precision(g);
                let static_total = static_total_of(parameters, precision, req.training)?;
                let budget = g.free_bytes.min(cap);
                let need = checked_add(static_total, RESERVE, "static size")?;
                if need <= budget {
                    return Ok((
                        precision,
                        ExecBackend::Gpu,
                        budget,
                        format!(
                            "auto: static state fits {} MiB free VRAM; GPU selected; {prec_reason}",
                            budget.div_ceil(MIB)
                        ),
                    ));
                }
                let budget = caps.host_budget().min(cap);
                return Ok((
                    Precision::Fp32,
                    ExecBackend::Cpu,
                    budget,
                    format!(
                        "auto: static state does not fit {} MiB free VRAM; using CPU host budget {} MiB; auto: CPU FP32",
                        g.free_bytes.div_ceil(MIB),
                        budget.div_ceil(MIB)
                    ),
                ));
            }
            let budget = caps.host_budget().min(cap);
            Ok((
                Precision::Fp32,
                ExecBackend::Cpu,
                budget,
                "auto: no CUDA GPU detected; CPU selected; auto: CPU FP32".into(),
            ))
        }
    }
}

fn resolve_backend(
    caps: &Caps,
    requested: BackendPref,
    static_total: u128,
    cap: Option<u128>,
) -> Result<(ExecBackend, u128, String), String> {
    let cap = cap.unwrap_or(u128::MAX);
    match requested {
        BackendPref::Cpu => {
            let budget = caps.host_budget().min(cap);
            Ok((
                ExecBackend::Cpu,
                budget,
                "backend explicitly requested: CPU".into(),
            ))
        }
        BackendPref::Gpu => {
            let g = caps
                .gpu
                .as_ref()
                .ok_or("GPU backend requested but no CUDA GPU was detected")?;
            let budget = g.free_bytes.min(cap);
            let need = checked_add(static_total, RESERVE, "static size")?;
            if need > budget {
                return Err(format!(
                    "GPU backend requested but static state {} MiB + reserve exceeds budget {} MiB \
                     (free VRAM {} MiB); reduce parameters/precision or request --backend cpu",
                    static_total.div_ceil(MIB),
                    budget.div_ceil(MIB),
                    g.free_bytes.div_ceil(MIB)
                ));
            }
            Ok((
                ExecBackend::Gpu,
                budget,
                format!(
                    "backend explicitly requested: GPU ({} MiB free)",
                    g.free_bytes.div_ceil(MIB)
                ),
            ))
        }
        BackendPref::Auto => {
            if let Some(g) = &caps.gpu {
                let budget = g.free_bytes.min(cap);
                let need = checked_add(static_total, RESERVE, "static size")?;
                if need <= budget {
                    return Ok((
                        ExecBackend::Gpu,
                        budget,
                        format!(
                            "auto: static state fits {} MiB free VRAM; GPU selected",
                            budget.div_ceil(MIB)
                        ),
                    ));
                }
                let budget = caps.host_budget().min(cap);
                return Ok((
                    ExecBackend::Cpu,
                    budget,
                    format!(
                        "auto: static state does not fit {} MiB free VRAM; using CPU host budget {} MiB",
                        g.free_bytes.div_ceil(MIB),
                        budget.div_ceil(MIB)
                    ),
                ));
            }
            let budget = caps.host_budget().min(cap);
            Ok((
                ExecBackend::Cpu,
                budget,
                "auto: no CUDA GPU detected; CPU selected".into(),
            ))
        }
    }
}

fn warnings_for(
    precision: Precision,
    backend: ExecBackend,
    nominal: bool,
    training: bool,
) -> Vec<String> {
    let mut w = Vec::new();
    if nominal {
        w.push(
            "nominal architecture: activation memory uses a single-layer width proxy, not a real graph"
                .to_string(),
        );
    }
    if !training {
        w.push("inference plan: training memory is higher (gradients + optimizer)".to_string());
    }
    match (precision, backend) {
        (Precision::Ternary, ExecBackend::Gpu) => w.push(
            "ternary packed GPU compute is experimental; storage savings do not imply packed compute"
                .to_string(),
        ),
        (Precision::Ternary, ExecBackend::Cpu) => w.push(
            "ternary packed CPU path is a scalar reference; no verified AVX-VNNI ternary kernel"
                .to_string(),
        ),
        (Precision::Fp16, ExecBackend::Gpu) => {
            w.push("FP16 training requires loss scaling to avoid underflow".to_string())
        }
        _ => {}
    }
    w
}

/// Plan one model/request against `caps`. Pure: no I/O, no training.
pub fn plan(caps: &Caps, req: &Request, profile: &str) -> Result<Plan, String> {
    if !(2..=MAX_DOCUMENT_BYTES).contains(&req.sequence) {
        return Err(format!("sequence must be in 2..={MAX_DOCUMENT_BYTES}"));
    }
    if req.batch_tokens == 0 {
        return Err("batch tokens must be positive".into());
    }
    if let Some(t) = req.assume_tflops {
        if !(t.is_finite() && t > 0.0) {
            return Err("assumed TFLOP/s must be a positive finite number".into());
        }
    }
    let (parameters, e, h, nominal) = arch_dims(req.arch)?;
    let (precision, backend, budget, reason) = match req.precision {
        Some(p) => {
            let static_total = static_total_of(parameters, p, req.training)?;
            let (backend, budget, backend_reason) =
                resolve_backend(caps, req.backend, static_total, req.budget_cap)?;
            (
                p,
                backend,
                budget,
                format!(
                    "{backend_reason}; precision explicitly requested: {}",
                    p.name()
                ),
            )
        }
        None => resolve_auto(caps, req, parameters)?,
    };
    let (weights_bytes, master_bytes, grad_bytes, adam_bytes) =
        static_bytes(parameters, precision, req.training)?;
    let static_total = static_total_of(parameters, precision, req.training)?;
    let reserve_and_static = checked_add(static_total, RESERVE, "static size")?;
    if reserve_and_static > budget {
        return Err(format!(
            "static state {} MiB + reserve exceeds {} budget {} MiB",
            static_total.div_ceil(MIB),
            backend.name(),
            budget.div_ceil(MIB)
        ));
    }
    let remaining = budget - reserve_and_static;
    let per_token = per_token_bytes(e, h)?;
    let sequence = req.sequence as u128;
    let sizing = size_microbatch(remaining, per_token, sequence, req.batch_tokens)?;
    let effective_tokens = checked_mul(
        checked_mul(sizing.micro_batch, sequence, "effective tokens")?,
        sizing.accumulation,
        "effective tokens",
    )?;
    let peak = checked_add(reserve_and_static, sizing.activation, "peak size")?;
    if peak > budget {
        return Err(format!(
            "peak estimate {} MiB exceeds budget {} MiB",
            peak.div_ceil(MIB),
            budget.div_ceil(MIB)
        ));
    }
    let flops_per_token = if req.training { 6 } else { 2 };
    let flops_per_step = checked_mul(
        checked_mul(flops_per_token, parameters, "FLOP count")?,
        effective_tokens,
        "FLOP count",
    )?;
    let est_seconds_per_step = req
        .assume_tflops
        .map(|t| flops_per_step as f64 / (t * 1e12));
    let warnings = warnings_for(precision, backend, nominal, req.training);
    Ok(Plan {
        profile: profile.to_string(),
        nominal,
        parameters,
        precision,
        backend,
        reason,
        training: req.training,
        sequence,
        batch_tokens: req.batch_tokens,
        micro_batch: sizing.micro_batch,
        accumulation: sizing.accumulation,
        effective_tokens,
        checkpointing: sizing.checkpointing,
        weights_bytes,
        master_bytes,
        grad_bytes,
        adam_bytes,
        static_bytes: static_total,
        activation_bytes: sizing.activation,
        peak_bytes: peak,
        budget_bytes: budget,
        flops_per_step,
        est_seconds_per_step,
        warnings,
    })
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Render a plan as single-line JSON.
pub fn render_plan(p: &Plan) -> String {
    let est = match p.est_seconds_per_step {
        Some(v) => format!("{v:.6}"),
        None => "null".to_string(),
    };
    let warnings = p
        .warnings
        .iter()
        .map(|w| format!("\"{}\"", json_escape(w)))
        .collect::<Vec<_>>()
        .join(",");
    format!(
        concat!(
            "{{\"profile\":\"{}\",\"nominal\":{},\"parameters\":{},\"precision\":\"{}\",",
            "\"backend\":\"{}\",\"training\":{},\"sequence\":{},\"batch_tokens\":{},",
            "\"micro_batch\":{},\"accumulation\":{},\"effective_tokens\":{},",
            "\"checkpointing\":{},\"weights_bytes\":{},\"master_bytes\":{},",
            "\"grad_bytes\":{},\"adam_bytes\":{},\"static_bytes\":{},",
            "\"activation_bytes\":{},\"peak_bytes\":{},\"peak_mib\":{},",
            "\"budget_mib\":{},\"flops_per_step\":{},\"est_seconds_per_step\":{},",
            "\"reason\":\"{}\",\"warnings\":[{}]}}"
        ),
        json_escape(&p.profile),
        p.nominal,
        p.parameters,
        p.precision.name(),
        p.backend.name(),
        p.training,
        p.sequence,
        p.batch_tokens,
        p.micro_batch,
        p.accumulation,
        p.effective_tokens,
        p.checkpointing,
        p.weights_bytes,
        p.master_bytes,
        p.grad_bytes,
        p.adam_bytes,
        p.static_bytes,
        p.activation_bytes,
        p.peak_bytes,
        p.peak_bytes.div_ceil(MIB),
        p.budget_bytes.div_ceil(MIB),
        p.flops_per_step,
        est,
        json_escape(&p.reason),
        warnings
    )
}

/// Progressive qualification targets (parameter counts, ascending).
const QUALIFY_TARGETS: &[(&str, u128)] = &[
    ("36.9k", 36_936),
    ("100k", 100_000),
    ("500k", 500_000),
    ("1m", 1_000_000),
    ("3m", 3_000_000),
    ("11.6m", 11_603_000),
    ("50m", 50_000_000),
    ("100m", 100_000_000),
    ("300m", 300_000_000),
    ("1b", 1_000_000_000),
];

fn parse_arch(name: &str) -> Option<Arch> {
    match name {
        "tiny" => Some(Arch::Nano(NanoConfig::tiny())),
        "smoke" | "36.9k" | "36936" => Some(Arch::Nano(NanoConfig::smoke())),
        "nano" | "11.6m" => Some(Arch::Nano(NanoConfig::nano())),
        "100k" => Some(Arch::Nominal(100_000)),
        "500k" => Some(Arch::Nominal(500_000)),
        "1m" => Some(Arch::Nominal(1_000_000)),
        "3m" => Some(Arch::Nominal(3_000_000)),
        "50m" => Some(Arch::Nominal(50_000_000)),
        "100m" => Some(Arch::Nominal(100_000_000)),
        "300m" => Some(Arch::Nominal(300_000_000)),
        "1b" => Some(Arch::Nominal(1_000_000_000)),
        _ => None,
    }
}

fn parse_flag<'a>(flags: &'a [String], name: &str) -> Result<Option<&'a str>, String> {
    let mut found = None;
    let mut i = 0;
    while i < flags.len() {
        if flags[i] == name {
            if found.is_some() {
                return Err(format!("duplicate {name}"));
            }
            found = Some(
                flags
                    .get(i + 1)
                    .map(String::as_str)
                    .ok_or_else(|| format!("{name} requires a value"))?,
            );
            i += 2;
        } else {
            i += 1;
        }
    }
    Ok(found)
}

fn parse_number<T: std::str::FromStr>(flags: &[String], name: &str) -> Result<Option<T>, String> {
    parse_flag(flags, name)?
        .map(|v| v.parse().map_err(|_| format!("invalid value for {name}")))
        .transpose()
}

struct Common {
    sequence: usize,
    batch_tokens: u128,
    precision: Option<Precision>,
    backend: BackendPref,
    cap: Option<u128>,
    tflops: Option<f64>,
}

fn parse_common(flags: &[String]) -> Result<Common, String> {
    let sequence = parse_number::<usize>(flags, "--sequence")?.unwrap_or(1024);
    let batch_tokens = parse_number::<u128>(flags, "--batch-tokens")?.unwrap_or(4096);
    let precision = match parse_flag(flags, "--precision")? {
        None | Some("auto") => None,
        Some(s) => {
            Some(Precision::parse(s).ok_or("expected --precision auto|fp32|bf16|fp16|ternary")?)
        }
    };
    let backend = match parse_flag(flags, "--backend")? {
        None => BackendPref::Auto,
        Some(s) => BackendPref::parse(s).ok_or("expected --backend auto|cpu|gpu")?,
    };
    let cap = parse_number::<u128>(flags, "--budget-mib")?
        .map(|mib| checked_mul(mib, MIB, "budget"))
        .transpose()?;
    let tflops = parse_number::<f64>(flags, "--tflops")?;
    Ok(Common {
        sequence,
        batch_tokens,
        precision,
        backend,
        cap,
        tflops,
    })
}

fn reject_unknown(flags: &[String], allowed: &[&str]) -> Result<(), String> {
    let mut i = 0;
    while i < flags.len() {
        let flag = flags[i].as_str();
        if !allowed.contains(&flag) {
            return Err(format!("unknown option {flag}"));
        }
        if i + 1 >= flags.len() {
            return Err(format!("{flag} requires a value"));
        }
        i += 2;
    }
    Ok(())
}

pub(crate) fn execute(args: &[String]) -> Result<String, String> {
    let Some((cmd, rest)) = args.split_first() else {
        return Err(
            "usage: plan PROFILE [flags] | qualify [flags] (PROFILE=tiny|smoke|nano|100k|500k|1m|3m|50m|100m|300m|1b)"
                .into(),
        );
    };
    match cmd.as_str() {
        "plan" => {
            let (profile, flags) = rest.split_first().ok_or("plan requires PROFILE")?;
            // `--inference` is a valueless boolean flag; strip it before the
            // value-pair parser so it is not mistaken for a flag with a value.
            let training = !flags.iter().any(|f| f == "--inference");
            let filtered: Vec<String> = flags
                .iter()
                .filter(|f| f.as_str() != "--inference")
                .cloned()
                .collect();
            reject_unknown(
                &filtered,
                &[
                    "--sequence",
                    "--batch-tokens",
                    "--precision",
                    "--backend",
                    "--budget-mib",
                    "--tflops",
                ],
            )?;
            let arch =
                parse_arch(profile).ok_or_else(|| format!("unknown plan profile {profile}"))?;
            let common = parse_common(&filtered)?;
            let caps = detect_caps()?;
            let req = Request {
                arch,
                sequence: common.sequence,
                batch_tokens: common.batch_tokens,
                precision: common.precision,
                backend: common.backend,
                training,
                budget_cap: common.cap,
                assume_tflops: common.tflops,
            };
            let plan = plan(&caps, &req, profile)?;
            Ok(render_plan(&plan))
        }
        "qualify" => {
            reject_unknown(
                rest,
                &[
                    "--sequence",
                    "--batch-tokens",
                    "--precision",
                    "--backend",
                    "--budget-mib",
                    "--tflops",
                ],
            )?;
            let common = parse_common(rest)?;
            let caps = detect_caps()?;
            let gpu = match &caps.gpu {
                Some(g) => format!(
                    "{{\"name\":\"{}\",\"compute\":\"{}.{}\",\"free_mib\":{},\"total_mib\":{},\"cuda\":{}}}",
                    json_escape(&g.name),
                    g.major,
                    g.minor,
                    g.free_bytes.div_ceil(MIB),
                    g.total_bytes.div_ceil(MIB),
                    g.cuda
                ),
                None => "null".to_string(),
            };
            let mut targets = Vec::new();
            for (name, _params) in QUALIFY_TARGETS {
                let arch = parse_arch(name).ok_or_else(|| format!("unknown target {name}"))?;
                let req = Request {
                    arch,
                    sequence: common.sequence,
                    batch_tokens: common.batch_tokens,
                    precision: common.precision,
                    backend: common.backend,
                    training: true,
                    budget_cap: common.cap,
                    assume_tflops: common.tflops,
                };
                match plan(&caps, &req, name) {
                    Ok(p) => {
                        let mut json = render_plan(&p);
                        // annotate feasibility just before the closing brace
                        json.pop();
                        json.push_str(",\"feasible\":true}");
                        targets.push(json);
                    }
                    Err(e) => targets.push(format!(
                        "{{\"profile\":\"{}\",\"feasible\":false,\"error\":\"{}\"}}",
                        json_escape(name),
                        json_escape(&e)
                    )),
                }
            }
            Ok(format!(
                concat!(
                    "{{\"host\":{{\"available_mib\":{},\"logical_cores\":{},\"avx2\":{},",
                    "\"avx_vnni\":{},\"gpu\":{}}},\"sequence\":{},\"batch_tokens\":{},",
                    "\"targets\":[{}]}}"
                ),
                caps.host_bytes.div_ceil(MIB),
                caps.cores,
                caps.features.avx2,
                caps.features.avx_vnni,
                gpu,
                common.sequence,
                common.batch_tokens,
                targets.join(",")
            ))
        }
        _ => Err("expected plan or qualify".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps_no_gpu() -> Caps {
        Caps {
            host_bytes: 8 * 1024 * MIB,
            cores: 12,
            features: CpuFeatures {
                avx2: true,
                fma: true,
                avx_vnni: true,
                ..CpuFeatures::default()
            },
            gpu: None,
        }
    }

    fn caps_ada(free_mib: u128) -> Caps {
        Caps {
            host_bytes: 8 * 1024 * MIB,
            cores: 12,
            features: CpuFeatures::default(),
            gpu: Some(Gpu {
                name: "Test GPU".into(),
                major: 8,
                minor: 9,
                total_bytes: 6144 * MIB,
                free_bytes: free_mib * MIB,
                cuda: true,
            }),
        }
    }

    fn req(arch: Arch) -> Request {
        Request {
            arch,
            sequence: 128,
            batch_tokens: 512,
            precision: None,
            backend: BackendPref::Auto,
            training: true,
            budget_cap: None,
            assume_tflops: None,
        }
    }

    #[test]
    fn integer_sqrt_is_exact() {
        assert_eq!(isqrt(0), 0);
        assert_eq!(isqrt(1), 1);
        assert_eq!(isqrt(3), 1);
        assert_eq!(isqrt(4), 2);
        assert_eq!(isqrt(15), 3);
        assert_eq!(isqrt(16), 4);
        assert_eq!(ceil_sqrt(17), 5);
        assert_eq!(ceil_sqrt(16), 4);
        for n in [10u128, 100, 1000, 1_000_000, 333_333_333] {
            let r = isqrt(n);
            assert!(r * r <= n && (r + 1) * (r + 1) > n, "n={n} r={r}");
        }
    }

    #[test]
    fn exact_nano_parameter_counts() {
        assert_eq!(nano_params(NanoConfig::smoke()).unwrap(), 36_936);
        let nano = nano_params(NanoConfig::nano()).unwrap();
        assert!(
            (11_500_000..12_000_000).contains(&nano),
            "nano params {nano}"
        );
    }

    #[test]
    fn fp32_static_state_is_sixteen_bytes_per_param() {
        let caps = caps_no_gpu();
        let p = plan(&caps, &req(Arch::Nano(NanoConfig::tiny())), "tiny").unwrap();
        assert_eq!(p.backend, ExecBackend::Cpu);
        assert_eq!(p.precision, Precision::Fp32);
        assert_eq!(p.weights_bytes, p.parameters * 4);
        assert_eq!(p.master_bytes, 0);
        assert_eq!(p.static_bytes, p.parameters * 16);
    }

    #[test]
    fn bf16_adds_fp32_master_weights() {
        let caps = caps_ada(6000);
        let p = plan(&caps, &req(Arch::Nano(NanoConfig::tiny())), "tiny").unwrap();
        assert_eq!(p.backend, ExecBackend::Gpu);
        assert_eq!(p.precision, Precision::Bf16);
        assert_eq!(p.weights_bytes, p.parameters * 2);
        assert_eq!(p.master_bytes, p.parameters * 4);
        // 2 + 4 (master) + 4 (grad) + 8 (Adam) = 18 bytes/param
        assert_eq!(p.static_bytes, p.parameters * 18);
    }

    #[test]
    fn ternary_storage_is_smaller_than_fp32() {
        let p32 = static_bytes(1_000_000, Precision::Fp32, true).unwrap();
        let pter = static_bytes(1_000_000, Precision::Ternary, true).unwrap();
        assert!(pter.0 < p32.0, "ternary weights {} < {}", pter.0, p32.0);
        // but the compute-state is still dominated by master/grad/adam
        assert!(pter.0 < p32.0 / 10);
    }

    #[test]
    fn requested_gpu_without_gpu_is_hard_error() {
        let caps = caps_no_gpu();
        let mut r = req(Arch::Nano(NanoConfig::tiny()));
        r.backend = BackendPref::Gpu;
        let e = plan(&caps, &r, "tiny").unwrap_err();
        assert!(e.contains("no CUDA GPU"), "{e}");
    }

    #[test]
    fn requested_gpu_when_static_too_big_does_not_fall_back() {
        let caps = caps_ada(256);
        let mut r = req(Arch::Nano(NanoConfig::nano()));
        r.backend = BackendPref::Gpu;
        let e = plan(&caps, &r, "nano").unwrap_err();
        assert!(e.contains("GPU backend requested"), "{e}");
        assert!(e.contains("--backend cpu"), "{e}");
    }

    #[test]
    fn auto_falls_back_to_cpu_with_explicit_reason() {
        let caps = caps_ada(8);
        let p = plan(&caps, &req(Arch::Nano(NanoConfig::nano())), "nano").unwrap();
        assert_eq!(p.backend, ExecBackend::Cpu);
        assert!(p.reason.contains("using CPU"), "{}", p.reason);
    }

    #[test]
    fn microbatch_and_accumulation_cover_global_tokens() {
        let caps = caps_ada(6000);
        let mut r = req(Arch::Nano(NanoConfig::tiny()));
        r.batch_tokens = 2048;
        r.sequence = 128;
        let p = plan(&caps, &r, "tiny").unwrap();
        assert!(p.micro_batch >= 1);
        assert!(p.accumulation >= 1);
        assert!(p.effective_tokens >= r.batch_tokens);
        assert_eq!(
            p.effective_tokens,
            p.micro_batch * p.sequence * p.accumulation
        );
        assert!(p.peak_bytes <= p.budget_bytes);
    }

    #[test]
    fn huge_model_is_infeasible() {
        let caps = caps_ada(6000);
        let mut r = req(Arch::Nominal(1_000_000_000));
        r.sequence = 1024;
        r.batch_tokens = 4096;
        let e = plan(&caps, &r, "1b").unwrap_err();
        assert!(e.contains("exceeds") || e.contains("fits"), "{e}");
    }

    #[test]
    fn checkpointing_enables_a_fit_when_plain_does_not() {
        // Pick remaining budget so that one full sequence does not fit but a
        // checkpointed window does.
        let e = 16u128;
        let h = 64u128;
        let per_token = per_token_bytes(e, h).unwrap();
        let sequence = 1024u128;
        let full = per_token * sequence;
        // Budget covers ~70% of one full sequence but more than one window.
        let remaining = full / 10 * 7;
        let sizing = size_microbatch(remaining, per_token, sequence, sequence).unwrap();
        assert!(sizing.checkpointing);
        assert_eq!(sizing.micro_batch, 1);
        assert!(sizing.activation <= remaining);
    }

    #[test]
    fn duration_only_when_throughput_is_supplied() {
        let caps = caps_no_gpu();
        let mut r = req(Arch::Nano(NanoConfig::tiny()));
        assert!(plan(&caps, &r, "tiny")
            .unwrap()
            .est_seconds_per_step
            .is_none());
        r.assume_tflops = Some(2.0);
        assert!(plan(&caps, &r, "tiny")
            .unwrap()
            .est_seconds_per_step
            .is_some());
    }

    #[test]
    fn invalid_requests_are_rejected() {
        let caps = caps_no_gpu();
        for (seq, tokens) in [(1usize, 512u128), (1024, 0)] {
            let mut r = req(Arch::Nano(NanoConfig::tiny()));
            r.sequence = seq;
            r.batch_tokens = tokens;
            assert!(plan(&caps, &r, "tiny").is_err());
        }
        let mut r = req(Arch::Nano(NanoConfig::tiny()));
        r.assume_tflops = Some(0.0);
        assert!(plan(&caps, &r, "tiny").is_err());
    }

    #[test]
    fn qualify_targets_are_ascending_and_complete() {
        assert_eq!(QUALIFY_TARGETS.len(), 10);
        for w in QUALIFY_TARGETS.windows(2) {
            assert!(w[0].1 < w[1].1, "{:?}", w);
        }
        for (name, _) in QUALIFY_TARGETS {
            assert!(parse_arch(name).is_some(), "missing arch for {name}");
        }
    }

    #[test]
    fn render_is_valid_shape() {
        let caps = caps_ada(6000);
        let p = plan(&caps, &req(Arch::Nano(NanoConfig::tiny())), "tiny").unwrap();
        let json = render_plan(&p);
        assert!(json.starts_with('{') && json.ends_with('}'));
        assert!(json.contains("\"backend\":\"gpu\""));
        assert!(!json.contains("\"feasible\""));
    }
}
