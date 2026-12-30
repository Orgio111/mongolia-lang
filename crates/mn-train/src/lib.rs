#![forbid(unsafe_code)]
mod adapter;
pub mod atomic_ckpt;
mod bitlm;
pub mod bitnet_158;
mod budget;
mod dataset;
pub mod ddp;
mod distill;
pub mod distill_v2;
mod head_adapter;
mod io;
pub mod kv_cache;
pub mod lora;
mod model;
mod nano;
mod nexus;
mod optim;
mod packed;
mod posttrain;
mod scheduler;
pub mod transformer;

use io::Dataset;
use optim::{Algorithm, State};
use std::{collections::HashMap, path::Path, str::FromStr};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Backend {
    Interpreter,
    Vm,
}

type Failure = (u8, String);
const HELP: &str = "mn-train train DATA OUTPUT [--steps N] [--batch N] [--seed N] [--optimizer sgd|adam|adamw] [--rate R] [--backend interpreter|vm]\nmn-train resume INPUT OUTPUT [--steps N] [--backend interpreter|vm]\nmn-train eval MODEL DATA [--backend interpreter|vm]\nmn-train inspect MODEL\nmn-train nexus-train DATA OUTPUT [--steps N] [--seed N] [--rate R] [--patch 1..32] [--backend interpreter|vm]\nmn-train nexus-resume INPUT OUTPUT DATA [--steps N] [--rate R] [--backend interpreter|vm]\nmn-train nexus-eval MODEL DATA [--backend interpreter|vm]\nmn-train nano-train DATA OUTPUT [--steps N] [--seed N] [--rate R] [--size smoke|nano|tiny] [--budget-mib N] [--backend cpu|cuda|cuda-full] [--accum N] [--clip R] [--window N]\nmn-train nano-resume INPUT OUTPUT DATA [--budget-mib N] [--steps N] [--rate R] [--backend cpu|cuda|cuda-full] [--accum N] [--clip R] [--window N]\nmn-train nano-eval MODEL DATA [--backend cpu|cuda|cuda-full]\nmn-train nano-generate MODEL PREFIX [--bytes N] [--temperature T] [--top-k K] [--top-p P] [--seed N]\nmn-train dataset-info PATH [--jsonl]\nmn-train quantize MODEL OUTPUT --scheme int8|int4|int8g|ternary [--group N] [--backend interp|vm]\nmn-train eval-quant MODEL DATA [--scheme S] [--group N] [--backend interp|vm]\nmn-train qat MODEL OUTPUT DATA --scheme int8|int4|int8g|ternary [--steps N] [--rate R] [--warmup N] [--clip R] [--group N] [--backend interp|vm]\nmn-train sft MODEL OUTPUT DATA [--steps N] [--rate R] [--backend interp|vm]\nmn-train nexus-generate MODEL PREFIX [--bytes N] [--patch 1..32] [--backend interp|vm]\nmn-train export MODEL OUTPUT\nmn-train adapter train MODE BASE STEPS OUT | eval MODE BASE IN | resume MODE BASE IN STEPS OUT (MODE=lora|nf4)\nmn-train distill train DATA STEPS OUT | eval DATA IN | resume DATA IN STEPS OUT\nmn-train head-adapter train BASE DATA RANK ALPHA STEPS OUT [--nf4 [--double-quant]] | resume BASE DATA IN STEPS OUT | eval BASE DATA IN [HELDOUT] | generate BASE DATA IN PREFIX [--bytes N] [--teacher NANO]\nmn-train bitlm train DATA STEPS OUT | resume DATA IN STEPS OUT | eval DATA IN\nmn-train packed export INPUT OUTPUT GROUP | verify INPUT | unpack INPUT OUTPUT\nmn-train estimate PROFILE [--sequence N] [--budget-mib N]\nmn-train plan PROFILE [--sequence N] [--batch-tokens N] [--precision auto|fp32|bf16|fp16|ternary] [--backend auto|cpu|gpu] [--budget-mib N] [--tflops R] [--inference]\nmn-train qualify [--sequence N] [--batch-tokens N] [--precision ...] [--backend ...] [--budget-mib N] [--tflops R]";

fn usage(msg: impl Into<String>) -> Failure {
    (2, msg.into())
}
fn failed(msg: String) -> Failure {
    (1, msg)
}

struct Options<'a>(HashMap<&'a str, &'a str>);
impl<'a> Options<'a> {
    fn parse(args: &'a [String], allowed: &[&str]) -> Result<Self, Failure> {
        let mut options = HashMap::new();
        for pair in args.chunks(2) {
            let [key, value] = pair else {
                return Err(usage("missing option value"));
            };
            if !allowed.contains(&key.as_str())
                || options.insert(key.as_str(), value.as_str()).is_some()
            {
                return Err(usage(format!("unknown or repeated option {key}")));
            }
        }
        Ok(Self(options))
    }
    fn number<T: FromStr>(&self, key: &str, default: T) -> Result<T, Failure> {
        self.0
            .get(key)
            .map(|v| {
                v.parse()
                    .map_err(|_| usage(format!("invalid value for {key}")))
            })
            .unwrap_or(Ok(default))
    }
    fn backend(&self) -> Result<Backend, Failure> {
        match self.0.get("--backend").copied().unwrap_or("interpreter") {
            "vm" => Ok(Backend::Vm),
            "interpreter" => Ok(Backend::Interpreter),
            _ => Err(usage("expected interpreter or vm")),
        }
    }
}

fn evaluate(s: &State, d: &Dataset, backend: Backend) -> Result<f64, String> {
    let mut loss = 0.0;
    for rows in d.rows.chunks(8) {
        let (mean, _) = model::batch(&s.weights, rows, backend, false)?;
        loss += mean * (rows.len() as f64 / d.rows.len() as f64);
    }
    if !loss.is_finite() {
        return Err("nonfinite evaluation loss".into());
    }
    Ok(loss)
}

pub(crate) fn cpu_features() -> &'static mn_core::hardware::CpuFeatures {
    static FEATS: std::sync::OnceLock<mn_core::hardware::CpuFeatures> = std::sync::OnceLock::new();
    FEATS.get_or_init(|| mn_core::hardware::detect(std::time::Duration::from_secs(1)).features)
}

pub fn run_cli(args: &[String]) -> Result<String, Failure> {
    execute(args)
}

fn execute(args: &[String]) -> Result<String, Failure> {
    let Some((cmd, rest)) = args.split_first() else {
        return Err(usage(HELP));
    };
    if cmd == "--help" && rest.is_empty() {
        return Ok(format!(
            "{HELP}\nmn-train transformer-train DATA OUTPUT [--steps N] [--rate R] [--seed N]\nmn-train transformer-eval MODEL DATA\nmn-train transformer-generate MODEL PREFIX [--bytes N]\nmn-train bench [--json]"
        ));
    }
    if cmd == "--version" && rest.is_empty() {
        return Ok(format!("mn-train {}", env!("CARGO_PKG_VERSION")));
    }
    match cmd.as_str() {
        "bitlm" => return bitlm::execute(rest).map_err(failed),
        "packed" => return packed::execute(rest).map_err(failed),
        "head-adapter" => return head_adapter::execute(rest).map_err(failed),
        "adapter" => return adapter::execute(rest).map_err(failed),
        "distill" => return distill::execute(rest).map_err(failed),
        "estimate" => return budget::execute(rest).map_err(failed),
        "plan" | "qualify" => return scheduler::execute(args).map_err(failed),
        "transformer-train" | "transformer-eval" | "transformer-generate" => {
            return transformer_execute(cmd, rest);
        }
        "bench" => return ai_bench_execute(rest),
        _ => (),
    }
    if cmd == "inspect" {
        let [p] = rest else { return Err(usage(HELP)) };
        let (s, _, _) = io::load(Path::new(p)).map_err(failed)?;
        return Ok(format!(
            "weights={}",
            s.weights.map(|x| x.to_string()).join(",")
        ));
    }
    if matches!(cmd.as_str(), "nexus-train" | "nexus-resume" | "nexus-eval") {
        return nexus_execute(cmd, rest);
    }
    if matches!(
        cmd.as_str(),
        "nano-train" | "nano-resume" | "nano-eval" | "nano-generate"
    ) {
        return nano_execute(cmd, rest);
    }
    if matches!(cmd.as_str(), "quantize" | "eval-quant" | "sft" | "qat") {
        return posttrain_execute(cmd, rest);
    }
    if cmd == "nexus-generate" || cmd == "export" {
        return generate_execute(cmd, rest);
    }
    if cmd == "dataset-info" {
        let (path, flags): (&Path, &[String]) = match rest {
            [p] => (Path::new(p), &[]),
            [p, f] => (Path::new(p), std::slice::from_ref(f)),
            _ => return Err(usage(HELP)),
        };
        let _ = flags;
        let jsonl = rest.iter().any(|a| a == "--jsonl");
        if rest.iter().any(|a| a.starts_with("--") && a != "--jsonl") {
            return Err(usage(HELP));
        }
        let ds = if jsonl {
            dataset::ByteDataset::load_jsonl(path)
        } else {
            dataset::ByteDataset::load(path, Some(b'\n'))
        }
        .map_err(failed)?;
        return Ok(format!(
            "documents={} bytes={} checksum={:#010x} duplicates_dropped={}",
            ds.documents.len(),
            ds.total_bytes(),
            ds.checksum,
            ds.duplicates_dropped
        ));
    }
    let [input, output, flags @ ..] = rest else {
        return Err(usage(HELP));
    };
    let allowed: &[&str] = match cmd.as_str() {
        "train" => &[
            "--steps",
            "--seed",
            "--batch",
            "--optimizer",
            "--rate",
            "--backend",
        ],
        "resume" => &["--steps", "--backend"],
        "eval" => &["--backend"],
        _ => return Err(usage(HELP)),
    };
    let opts = Options::parse(flags, allowed)?;
    let backend = opts.backend()?;
    let input = Path::new(input);
    let output = Path::new(output);
    if cmd == "eval" {
        let (s, _, _) = io::load(input).map_err(failed)?;
        let data = Dataset::load(output).map_err(failed)?;
        return Ok(format!(
            "step={} loss={}",
            s.step,
            evaluate(&s, &data, backend).map_err(failed)?
        ));
    }
    let (mut state, data, size) = if cmd == "resume" {
        io::load(input).map_err(failed)?
    } else {
        let algo = match opts.0.get("--optimizer").copied().unwrap_or("adam") {
            "sgd" => Algorithm::Sgd,
            "adam" => Algorithm::Adam,
            "adamw" => Algorithm::AdamW,
            _ => return Err(usage("unknown optimizer")),
        };
        let state = State::new(
            algo,
            opts.number("--rate", 0.01)?,
            opts.number("--seed", 42)?,
        )
        .map_err(usage)?;
        let size = opts.number("--batch", 2)?;
        if !(1..=8).contains(&size) {
            return Err(usage("batch size must be 1..8"));
        }
        (state, Dataset::load(input).map_err(failed)?, size)
    };
    let steps = opts.number::<u64>("--steps", 1)?;
    if steps > optim::MAX_STEPS - state.step {
        return Err(usage("training step limit exceeded"));
    }
    for _ in 0..steps {
        let rows = data.batch(state.step, size).map_err(failed)?;
        let (_, gradient) = model::batch(&state.weights, &rows, backend, true).map_err(failed)?;
        state.update(&gradient).map_err(failed)?;
    }
    let loss = evaluate(&state, &data, backend).map_err(failed)?;
    io::save(output, &state, &data, size).map_err(failed)?;
    Ok(format!("step={} loss={loss}", state.step))
}

fn nexus_execute(cmd: &str, rest: &[String]) -> Result<String, Failure> {
    // nexus-train DATA OUTPUT [--steps N] [--seed N] [--rate R] [--patch 1..32] [--backend interpreter|vm]
    // nexus-resume INPUT OUTPUT DATA [--steps N] [--rate R] [--backend interpreter|vm]
    // nexus-eval MODEL DATA [--backend interpreter|vm]
    let (input, output, data_path, flags): (&Path, Option<&Path>, Option<&Path>, &[String]) =
        match cmd {
            "nexus-train" => {
                let [i, o, f @ ..] = rest else {
                    return Err(usage(HELP));
                };
                (Path::new(i), Some(Path::new(o)), Some(Path::new(i)), f)
            }
            "nexus-resume" => {
                let [i, o, d, f @ ..] = rest else {
                    return Err(usage(HELP));
                };
                (Path::new(i), Some(Path::new(o)), Some(Path::new(d)), f)
            }
            _ => {
                let [i, d, f @ ..] = rest else {
                    return Err(usage(HELP));
                };
                (Path::new(i), None, Some(Path::new(d)), f)
            }
        };
    let allowed: &[&str] = match cmd {
        "nexus-train" => &["--steps", "--seed", "--rate", "--patch", "--backend"],
        "nexus-resume" => &["--steps", "--rate", "--backend"],
        _ => &["--backend"],
    };
    let opts = Options::parse(flags, allowed)?;
    let backend = opts.backend()?;
    let data_path = data_path.expect("data path");
    let dataset = dataset::ByteDataset::load(data_path, Some(b'\n')).map_err(failed)?;
    if cmd == "nexus-eval" {
        let bytes =
            std::fs::read(input).map_err(|e| failed(format!("{}: {e}", input.display())))?;
        let state = nexus::NexusState::from_mnmf(&bytes).map_err(failed)?;
        let corpus: Vec<u8> = dataset.documents.concat();
        let model = nexus::NexusModel::new(&corpus, 8, backend, false).map_err(failed)?;
        let (loss, _) = model.evaluate(&state.weights, false).map_err(failed)?;
        return Ok(format!("step={} loss={loss}", state.step));
    }
    let output = output.expect("output path");
    let mut state = if cmd == "nexus-resume" {
        let bytes =
            std::fs::read(input).map_err(|e| failed(format!("{}: {e}", input.display())))?;
        nexus::NexusState::from_mnmf(&bytes).map_err(failed)?
    } else {
        nexus::NexusState::new(opts.number::<u64>("--seed", 42)?)
    };
    let cfg = nexus::Config {
        steps: opts.number::<usize>("--steps", 20)?,
        rate: opts.number::<f64>("--rate", 0.01)?,
        patch: opts.number::<i64>("--patch", 8)?,
        horizon: 8,
    };
    if !(1..=32).contains(&cfg.patch) {
        return Err(usage("patch must be in 1..32"));
    }
    let loss = nexus::train(&mut state, &dataset.documents, &cfg, backend).map_err(failed)?;
    let bytes = state.to_mnmf().map_err(failed)?;
    save_posttrain(output, &bytes)?;
    Ok(format!("step={} loss={loss}", state.step))
}

fn train_knobs(opts: &Options<'_>) -> Result<(usize, f32, usize), Failure> {
    let accum = opts.number::<usize>("--accum", 1)?;
    let clip = opts.number::<f32>("--clip", 0.0)?;
    let window = opts.number::<usize>("--window", 0)?;
    if accum == 0 {
        return Err(usage("--accum must be positive"));
    }
    if !(clip.is_finite() && clip >= 0.0) {
        return Err(usage("--clip must be finite and non-negative"));
    }
    if window == 1 {
        return Err(usage("--window must be 0 (off) or at least 2"));
    }
    Ok((accum, clip, window))
}

/// Dispatch Nano training to plain / accumulated / windowed truncated BPTT
/// based on `--accum`, `--clip` and `--window`. Windowed training subsumes
/// accumulation and clipping; the default path is unchanged.
fn nano_train(
    state: &mut nano::NanoState,
    docs: &[Vec<u8>],
    steps: usize,
    rate: f32,
    backend: &nano::NanoBackend,
    opts: &Options<'_>,
) -> Result<f32, Failure> {
    let (accum, clip, window) = train_knobs(opts)?;
    if window > 0 {
        nano::train_windows_on(state, docs, steps, rate, window, accum, clip, backend)
            .map_err(failed)
    } else if accum > 1 || clip > 0.0 {
        nano::train_accum_on(state, docs, steps, rate, accum, clip, backend).map_err(failed)
    } else {
        nano::train_on(state, docs, steps, rate, backend).map_err(failed)
    }
}

fn nano_execute(cmd: &str, rest: &[String]) -> Result<String, Failure> {
    let (paths, flags): (Vec<String>, &[String]) = match cmd {
        "nano-train" => match rest {
            [d, o, f @ ..] => (vec![d.clone(), o.clone()], f),
            _ => return Err(usage(HELP)),
        },
        "nano-resume" => match rest {
            [i, o, d, f @ ..] => (vec![i.clone(), o.clone(), d.clone()], f),
            _ => return Err(usage(HELP)),
        },
        _ => match rest {
            [m, d, f @ ..] if cmd == "nano-eval" => (vec![m.clone(), d.clone()], f),
            [m, prefix, f @ ..] if cmd == "nano-generate" => (vec![m.clone(), prefix.clone()], f),
            _ => return Err(usage(HELP)),
        },
    };
    let allowed: &[&str] = match cmd {
        "nano-train" => &[
            "--steps",
            "--seed",
            "--rate",
            "--size",
            "--backend",
            "--budget-mib",
            "--accum",
            "--clip",
            "--window",
        ],
        "nano-resume" => &[
            "--steps",
            "--rate",
            "--backend",
            "--budget-mib",
            "--accum",
            "--clip",
            "--window",
        ],
        "nano-generate" => &["--bytes", "--temperature", "--top-k", "--top-p", "--seed"],
        _ => &["--backend"],
    };
    let opts = Options::parse(flags, allowed)?;
    let backend = match opts.0.get("--backend").copied().unwrap_or("cpu") {
        "cpu" => nano::NanoBackend::Cpu,
        mode @ ("cuda" | "cuda-full") => {
            let worker = std::env::var_os("MN_CUDA_WORKER")
                .map(std::path::PathBuf::from)
                .ok_or_else(|| failed(format!("--backend {mode} needs MN_CUDA_WORKER")))?;
            if mode == "cuda-full" {
                nano::NanoBackend::CudaFull { worker }
            } else {
                nano::NanoBackend::Cuda { worker }
            }
        }
        other => return Err(usage(format!("unknown --backend {other}"))),
    };
    let steps = opts.number("--steps", 20usize)?;
    let rate = opts.number::<f32>("--rate", 0.001)?;
    if !(rate > 0.0 && rate <= 1.0) {
        return Err(usage("--rate must be in (0, 1]"));
    }
    let load_docs = |p: &str| -> Result<Vec<Vec<u8>>, Failure> {
        let ds = dataset::ByteDataset::load(Path::new(p), None).map_err(failed)?;
        Ok(ds.documents)
    };
    let budget_mib = opts.number("--budget-mib", 10240usize)?;
    let admit = |cfg, docs: &[Vec<u8>]| {
        budget::admit(
            cfg,
            docs.iter().map(Vec::len).max().unwrap_or(0),
            budget_mib,
        )
        .map_err(failed)
    };
    match cmd {
        "nano-train" => {
            let docs = load_docs(&paths[0])?;
            if docs.is_empty() || docs.iter().all(|d| d.len() < 2) {
                return Err(failed("nano-train needs documents of length >= 2".into()));
            }
            let seed = opts.number::<u64>("--seed", 1)?;
            let cfg = match opts.0.get("--size").copied().unwrap_or("smoke") {
                "tiny" => nano::NanoConfig::tiny(),
                "nano" => nano::NanoConfig::nano(),
                "smoke" => nano::NanoConfig::smoke(),
                other => return Err(usage(format!("unknown --size {other}"))),
            };
            admit(cfg, &docs)?;
            let mut state = nano::NanoState::new(seed, cfg).map_err(failed)?;
            let loss = nano_train(&mut state, &docs, steps, rate, &backend, &opts)?;
            let bytes = state.to_mnmf().map_err(failed)?;
            save_posttrain(Path::new(&paths[1]), &bytes)?;
            Ok(format!(
                "step={} loss={loss} params={}",
                state.step,
                state.param_count()
            ))
        }
        "nano-resume" => {
            let input = budget::read_nano(&paths[0], budget_mib).map_err(failed)?;
            let mut state = nano::NanoState::from_mnmf(&input).map_err(failed)?;
            let docs = load_docs(&paths[2])?;
            admit(state.cfg, &docs)?;
            let loss = nano_train(&mut state, &docs, steps, rate, &backend, &opts)?;
            let bytes = state.to_mnmf().map_err(failed)?;
            save_posttrain(Path::new(&paths[1]), &bytes)?;
            Ok(format!(
                "step={} loss={loss} params={}",
                state.step,
                state.param_count()
            ))
        }
        "nano-generate" => {
            let input = budget::read_nano(&paths[0], budget_mib).map_err(failed)?;
            let state = nano::NanoState::from_mnmf(&input).map_err(failed)?;
            let nbytes = opts.number::<usize>("--bytes", 16)?;
            let cfg = nano::SampleConfig {
                temperature: opts.number::<f32>("--temperature", 0.0)?,
                top_k: opts.number::<usize>("--top-k", 0)?,
                top_p: opts.number::<f32>("--top-p", 1.0)?,
                seed: opts.number::<u64>("--seed", 1)?,
            };
            let out = nano::generate(&state, paths[1].as_bytes(), nbytes, cfg).map_err(failed)?;
            Ok(String::from_utf8_lossy(&out).into_owned())
        }
        _ => {
            let input = budget::read_nano(&paths[0], budget_mib).map_err(failed)?;
            let state = nano::NanoState::from_mnmf(&input).map_err(failed)?;
            let docs = load_docs(&paths[1])?;
            admit(state.cfg, &docs)?;
            let loss = nano::evaluate_on(&state, &docs, &backend).map_err(failed)?;
            Ok(format!("loss={loss} params={}", state.param_count()))
        }
    }
}

fn read_state(path: &Path) -> Result<nexus::NexusState, Failure> {
    let bytes = std::fs::read(path).map_err(|e| failed(format!("{}: {e}", path.display())))?;
    nexus::NexusState::from_mnmf(&bytes).map_err(failed)
}

fn save_posttrain(path: &Path, bytes: &[u8]) -> Result<(), Failure> {
    save_checkpoint(path, bytes, true).map_err(failed)
}

// Publish only a complete synced file. A hard link gives create-only callers
// an atomic no-replace operation even when another writer races us.
fn save_checkpoint(path: &Path, bytes: &[u8], replace: bool) -> Result<(), String> {
    use std::{
        fs,
        io::Write,
        sync::atomic::{AtomicU64, Ordering},
    };
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let temp = path.with_file_name(format!(
        ".mn-{}-{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    if temp == path {
        return Err("reserved checkpoint name".into());
    }
    let mut file = fs::File::create_new(&temp).map_err(|e| format!("{}: {e}", temp.display()))?;
    let result = file
        .write_all(bytes)
        .and_then(|_| file.sync_all())
        .and_then(|_| {
            if replace {
                fs::rename(&temp, path)
            } else {
                fs::hard_link(&temp, path)
            }
        });
    if result.is_err() || !replace {
        let _ = fs::remove_file(&temp);
    }
    result.map_err(|e| format!("{}: {e}", path.display()))
}

fn posttrain_execute(cmd: &str, rest: &[String]) -> Result<String, Failure> {
    const ROWS: usize = 11;
    const COLS: usize = 1;
    let (input, output, flags): (&Path, Option<&Path>, &[String]) = match cmd {
        "quantize" => {
            let [i, o, f @ ..] = rest else {
                return Err(usage(HELP));
            };
            (Path::new(i), Some(Path::new(o)), f)
        }
        "sft" | "qat" => {
            let [i, o, _d, f @ ..] = rest else {
                return Err(usage(HELP));
            };
            (Path::new(i), Some(Path::new(o)), f)
        }
        _ => {
            let [i, _d, f @ ..] = rest else {
                return Err(usage(HELP));
            };
            (Path::new(i), None, f)
        }
    };
    let allowed: &[&str] = match cmd {
        "quantize" | "eval-quant" => &["--scheme", "--group", "--backend"],
        "qat" => &[
            "--scheme",
            "--group",
            "--steps",
            "--rate",
            "--warmup",
            "--clip",
            "--backend",
        ],
        _ => &["--steps", "--rate", "--seed", "--backend"],
    };
    let opts = Options::parse(flags, allowed)?;
    let backend = opts.backend()?;
    let scheme = opts.0.get("--scheme").copied().unwrap_or("int8");
    let scheme = posttrain::QuantScheme::parse(scheme)
        .ok_or_else(|| usage("scheme must be int8|int4|int8g|ternary"))?;
    let group = opts.number::<usize>(
        "--group",
        if scheme == posttrain::QuantScheme::Ternary {
            COLS
        } else {
            4
        },
    )?;
    if group == 0 {
        return Err(usage("group must be positive"));
    }
    let input_bytes = read_state_bytes(input)?;
    let mut state = nexus::NexusState::from_mnmf(&input_bytes).map_err(failed)?;
    let data_path = match cmd {
        "eval-quant" => {
            let [_, d, ..] = rest else {
                return Err(usage(HELP));
            };
            Path::new(d)
        }
        "sft" | "qat" => {
            let [_, _, d, ..] = rest else {
                return Err(usage(HELP));
            };
            Path::new(d)
        }
        _ => input,
    };
    if cmd == "quantize" {
        let q = posttrain::quantize_weights(&state.weights, ROWS, COLS, scheme, group)
            .map_err(failed)?;
        // Portable MNMF: dequantized f64 weights (readable anywhere) plus a
        // `quant/bits_per_param` scalar recording the true packed cost.
        let mut out = state.clone();
        out.weights = q.dequantized;
        let mut model = mn_core::model_format::read_model(&input_bytes, &[nexus::ARCH])
            .map_err(|e| failed(e.to_string()))?;
        model.tensors.retain(|t| {
            !matches!(
                t.name.as_str(),
                "weights"
                    | "qat/config"
                    | "quant/bits_per_param"
                    | "quant/payload_bytes"
                    | "quant/ternary"
            )
        });
        let mut stats = String::new();
        if let Some((counts, clipped)) = q.ternary {
            let n = (ROWS * COLS) as f64;
            stats = format!(
                " group={group} zero_ratio={:.6} clipped_ratio={:.6}",
                counts.zero as f64 / n,
                clipped as f64 / n
            );
            model.tensors.push(mn_core::model_format::TensorRecord {
                name: "quant/ternary".into(),
                shape: vec![6],
                data: vec![
                    1.,
                    group.min(ROWS * COLS) as f64,
                    counts.negative as f64,
                    counts.zero as f64,
                    counts.positive as f64,
                    clipped as f64,
                ],
            });
        }
        model.tensors.push(mn_core::model_format::TensorRecord {
            name: "weights".into(),
            shape: vec![ROWS as u64, COLS as u64],
            data: out.weights.clone(),
        });
        model.tensors.push(mn_core::model_format::TensorRecord {
            name: "quant/bits_per_param".into(),
            shape: vec![],
            data: vec![q.bits_per_param],
        });
        model.tensors.push(mn_core::model_format::TensorRecord {
            name: "quant/payload_bytes".into(),
            shape: vec![],
            data: vec![q.payload_bytes as f64],
        });
        let bytes =
            mn_core::model_format::write_model(&model).map_err(|e| failed(e.to_string()))?;
        let output = output.expect("output path");
        save_posttrain(output, &bytes)?;
        // Honest accounting: MNMF v1 stores f64 only, so the file holds
        // dequantized weights; payload_bytes is the would-be packed size.
        return Ok(format!(
            "scheme={} bits_per_param={:.3} payload_bytes={} file_bytes={}{stats} (MNMF v1 f64 dequantized; packed payload not stored)",
            scheme.name(),
            q.bits_per_param,
            q.payload_bytes,
            bytes.len()
        ));
    }
    let dataset = dataset::ByteDataset::load(data_path, Some(b'\n')).map_err(failed)?;
    let corpus: Vec<u8> = dataset.documents.concat();
    if cmd == "eval-quant" {
        let model = nexus::NexusModel::new(&corpus, 8, backend, false).map_err(failed)?;
        let fp_loss = posttrain::loss_of(&state.weights, &model).map_err(failed)?;
        let q = posttrain::quantize_weights(&state.weights, ROWS, COLS, scheme, group)
            .map_err(failed)?;
        let q_loss = posttrain::loss_of(&q.dequantized, &model).map_err(failed)?;
        return Ok(format!(
            "scheme={} bits_per_param={:.3} fp_loss={fp_loss:.6} quant_loss={q_loss:.6} delta={:.6}",
            scheme.name(),
            q.bits_per_param,
            q_loss - fp_loss
        ));
    }
    // sft: documents are "prompt\t{response}" lines is too fragile; the
    // dataset engine splits on '\n', so each document is a response and
    // the prompt mask is realized by supervising response bytes only
    // (see posttrain::train_sft). Code-shaped responses split on the last
    // '|' are compiler-verified before training; prompt is context only.
    let output = output.expect("output path");
    let cfg = nexus::Config {
        steps: opts.number::<usize>("--steps", 20)?,
        rate: opts.number::<f64>("--rate", 0.01)?,
        patch: 8,
        horizon: 8,
    };
    if cmd == "qat" {
        let qat = posttrain::Qat {
            scheme,
            group,
            warmup: opts.number("--warmup", 0)?,
            clip: opts.number("--clip", f64::MAX)?,
        };
        qat.check(&input_bytes).map_err(failed)?;
        let loss = posttrain::train_qat(&mut state, &dataset.documents, &cfg, backend, qat)
            .map_err(failed)?;
        let bytes = qat.checkpoint(&state).map_err(failed)?;
        save_posttrain(output, &bytes)?;
        return Ok(format!(
            "scheme={} step={} quantized_loss={loss}",
            scheme.name(),
            state.step
        ));
    }
    let examples: Vec<posttrain::SftExample> = dataset
        .documents
        .iter()
        .map(|doc| {
            // Split on the last '|': left = prompt (context, masked),
            // right = response (supervised; compiler-verified if code).
            let text = String::from_utf8_lossy(doc).into_owned();
            let has_cyrillic = text
                .chars()
                .any(|ch| ('\u{0400}'..='\u{052f}').contains(&ch));
            match text.rsplit_once('|') {
                Some((prompt, response)) => posttrain::SftExample {
                    prompt: prompt.as_bytes().to_vec(),
                    response: response.as_bytes().to_vec(),
                    verify_code: true,
                    language: posttrain::SftLanguage::Code,
                },
                None => posttrain::SftExample {
                    prompt: b"? ".to_vec(),
                    response: doc.clone(),
                    verify_code: false,
                    language: if has_cyrillic {
                        posttrain::SftLanguage::Mongolian
                    } else {
                        posttrain::SftLanguage::English
                    },
                },
            }
        })
        .collect();
    let loss =
        posttrain::train_sft_bilingual(&mut state, &examples, &cfg, backend).map_err(failed)?;
    let bytes = state.to_mnmf().map_err(failed)?;
    save_posttrain(output, &bytes)?;
    Ok(format!("step={} loss={loss}", state.step))
}

fn generate_execute(cmd: &str, rest: &[String]) -> Result<String, Failure> {
    if cmd == "export" {
        // Portable MNMF export: re-validate and rewrite canonically. The
        // output is the same v1 format (no hardware-specific payload), so
        // it loads identically on any machine; packed SIMD/CUDA caches are
        // separate and never written here.
        let [i, o] = rest else {
            return Err(usage(HELP));
        };
        let bytes = read_state_bytes(Path::new(i))?;
        let model = mn_core::model_format::read_model(&bytes, &[nexus::ARCH])
            .map_err(|e| failed(e.to_string()))?;
        let out = mn_core::model_format::write_model(&model).map_err(|e| failed(e.to_string()))?;
        std::fs::write(o, &out).map_err(|e| failed(format!("{o}: {e}")))?;
        return Ok(format!(
            "exported bytes={} parameters={}",
            out.len(),
            model.parameter_count().map_err(|e| failed(e.to_string()))?
        ));
    }
    let [model_path, prefix, flags @ ..] = rest else {
        return Err(usage(HELP));
    };
    let opts = Options::parse(flags, &["--bytes", "--patch", "--backend"])?;
    let backend = opts.backend()?;
    let state = read_state(Path::new(model_path))?;
    let patch = opts.number::<i64>("--patch", 8)?;
    if !(1..=32).contains(&patch) {
        return Err(usage("patch must be in 1..32"));
    }
    let generated = nexus::generate_incremental(
        &state,
        prefix.as_bytes(),
        opts.number::<usize>("--bytes", 16)?,
        patch,
        backend,
    )
    .map_err(failed)?;
    Ok(String::from_utf8_lossy(&generated).into_owned())
}

fn read_state_bytes(path: &Path) -> Result<Vec<u8>, Failure> {
    std::fs::read(path).map_err(|e| failed(format!("{}: {e}", path.display())))
}

fn transformer_execute(cmd: &str, rest: &[String]) -> Result<String, Failure> {
    match cmd {
        "transformer-train" => {
            let [data_path, out_path, flags @ ..] = rest else {
                return Err(usage(
                    "transformer-train DATA OUTPUT [--steps N] [--rate R] [--seed N]",
                ));
            };
            let opts = Options::parse(flags, &["--steps", "--rate", "--seed"])?;
            let steps = opts.number::<usize>("--steps", 20)?;
            let rate = opts.number::<f32>("--rate", 0.03)?;
            let seed = opts.number::<u64>("--seed", 42)?;
            if steps == 0 || !(rate.is_finite() && rate > 0.0) {
                return Err(usage("invalid --steps or --rate"));
            }
            let data = std::fs::read(data_path).map_err(|e| failed(format!("{data_path}: {e}")))?;
            let mut model =
                transformer::TransformerModel::new(transformer::TransformerConfig::tiny(), seed)
                    .map_err(failed)?;
            let (init_loss, final_loss) = model.train_bytes(&data, steps, rate).map_err(failed)?;
            atomic_ckpt::save_atomic(Path::new(out_path), &model).map_err(failed)?;
            Ok(format!(
                "model=transformer steps={steps} initial_loss={init_loss:.6} final_loss={final_loss:.6} params={} saved={out_path}",
                model.param_count()
            ))
        }
        "transformer-eval" => {
            let [model_path, data_path] = rest else {
                return Err(usage("transformer-eval MODEL DATA"));
            };
            let model = atomic_ckpt::load_atomic(Path::new(model_path)).map_err(failed)?;
            let data = std::fs::read(data_path).map_err(|e| failed(format!("{data_path}: {e}")))?;
            let loss = model.eval_bytes(&data).map_err(failed)?;
            Ok(format!(
                "model=transformer step={} loss={loss:.6}",
                model.step
            ))
        }
        _ => {
            let [model_path, prefix, flags @ ..] = rest else {
                return Err(usage("transformer-generate MODEL PREFIX [--bytes N]"));
            };
            let opts = Options::parse(flags, &["--bytes"])?;
            let n_bytes = opts.number::<usize>("--bytes", 8)?;
            let model = atomic_ckpt::load_atomic(Path::new(model_path)).map_err(failed)?;
            let prompt: Vec<usize> = if prefix.is_empty() {
                vec![b' ' as usize]
            } else {
                prefix.bytes().map(usize::from).collect()
            };
            let out = model
                .generate(
                    &prompt,
                    n_bytes,
                    kv_cache::KvCacheConfig {
                        n_layers: model.cfg.n_layers,
                        n_kv_heads: model.cfg.n_kv_heads,
                        head_dim: model.cfg.head_dim(),
                        mode: kv_cache::KvCacheMode::Paged { block_size: 16 },
                        precision: kv_cache::KvPrecision::Fp32,
                    },
                )
                .map_err(failed)?;
            let bytes: Vec<u8> = out.into_iter().map(|t| (t & 0xff) as u8).collect();
            Ok(String::from_utf8_lossy(&bytes).into_owned())
        }
    }
}

fn ai_bench_execute(rest: &[String]) -> Result<String, Failure> {
    use std::time::Instant;
    let json_out = match rest {
        [] => false,
        [f] if f == "--json" => true,
        _ => return Err(usage("bench [--json]")),
    };
    let feats = cpu_features();
    let (m, k, n) = (64usize, 64usize, 64usize);
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 29) as f32) * 0.05).collect();
    let b: Vec<f32> = (0..k * n).map(|i| ((i % 31) as f32) * 0.04).collect();
    let iters = 20u32;
    let t0 = Instant::now();
    let mut checksum = 0.0f32;
    for _ in 0..iters {
        let c =
            mn_core::simd::gemm_f32_scalar(&a, &b, m, k, n).map_err(|e| failed(e.to_string()))?;
        checksum += c[0];
    }
    let scalar_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
    let t1 = Instant::now();
    let mut checksum_simd = 0.0f32;
    for _ in 0..iters {
        let c =
            mn_core::simd::gemm_f32(&a, &b, m, k, n, feats).map_err(|e| failed(e.to_string()))?;
        checksum_simd += c[0];
    }
    let simd_ms = t1.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
    let speedup = scalar_ms / simd_ms.max(1e-9);

    let layer = bitnet_158::BitLinear158::from_master(n, k, b.clone()).map_err(failed)?;
    let t2 = Instant::now();
    for _ in 0..iters {
        let y = layer.forward_packed(&a, m).map_err(failed)?;
        checksum_simd += y[0] * 0.0;
    }
    let bitnet_ms = t2.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
    let _ = (checksum, checksum_simd);
    if json_out {
        Ok(format!(
            "{{\"avx2\":{},\"fma\":{},\"gemm_64_scalar_ms\":{scalar_ms:.4},\"gemm_64_simd_ms\":{simd_ms:.4},\"gemm_speedup\":{speedup:.2},\"bitnet_158_64_ms\":{bitnet_ms:.4},\"bitnet_compression_vs_fp32\":{:.2}}}",
            feats.avx2,
            feats.fma,
            layer.compression_ratio_vs_fp32()
        ))
    } else {
        Ok(format!(
            "ai bench (avx2={} fma={}):\n  gemm_f32 64x64 scalar : {scalar_ms:.4} ms\n  gemm_f32 64x64 simd   : {simd_ms:.4} ms ({speedup:.2}x)\n  bitnet_158 64x64      : {bitnet_ms:.4} ms ({:.2}x vs fp32)",
            feats.avx2,
            feats.fma,
            layer.compression_ratio_vs_fp32()
        ))
    }
}
