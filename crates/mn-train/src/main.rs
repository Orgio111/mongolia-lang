#![forbid(unsafe_code)]
mod dataset;
mod io;
mod model;
mod nano;
mod nexus;
mod optim;
mod posttrain;

use io::Dataset;
use optim::{Algorithm, State};
use std::{collections::HashMap, env, path::Path, process::ExitCode, str::FromStr};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Backend {
    Interpreter,
    Vm,
}

type Failure = (u8, String);
const HELP: &str = "mn-train train DATA OUTPUT [--steps N] [--batch N] [--seed N] [--optimizer sgd|adam|adamw] [--rate R] [--backend interpreter|vm]\nmn-train resume INPUT OUTPUT [--steps N] [--backend interpreter|vm]\nmn-train eval MODEL DATA [--backend interpreter|vm]\nmn-train inspect MODEL\nmn-train nexus-train DATA OUTPUT [--steps N] [--seed N] [--rate R] [--patch 1..32] [--backend interpreter|vm]\nmn-train nexus-resume INPUT OUTPUT DATA [--steps N] [--rate R] [--backend interpreter|vm]\nmn-train nexus-eval MODEL DATA [--backend interpreter|vm]\nmn-train nano-train DATA OUTPUT [--steps N] [--seed N] [--rate R] [--size smoke|nano|tiny] [--backend cpu|cuda]\nmn-train nano-resume INPUT OUTPUT DATA [--steps N] [--rate R] [--backend cpu|cuda]\nmn-train nano-eval MODEL DATA [--backend cpu|cuda]\nmn-train nano-generate MODEL PREFIX [--bytes N] [--temperature T] [--top-k K] [--top-p P] [--seed N]\nmn-train dataset-info PATH [--jsonl]\nmn-train quantize MODEL OUTPUT --scheme int8|int4|int8g|ternary [--group N] [--backend interp|vm]\nmn-train eval-quant MODEL DATA [--scheme S] [--group N] [--backend interp|vm]\nmn-train qat MODEL OUTPUT DATA --scheme int8|int4|int8g|ternary [--steps N] [--rate R] [--group N] [--backend interp|vm]\nmn-train sft MODEL OUTPUT DATA [--steps N] [--rate R] [--backend interp|vm]\nmn-train nexus-generate MODEL PREFIX [--bytes N] [--patch 1..32] [--backend interp|vm]\nmn-train export MODEL OUTPUT";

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

fn execute(args: &[String]) -> Result<String, Failure> {
    let Some((cmd, rest)) = args.split_first() else {
        return Err(usage(HELP));
    };
    if cmd == "--help" && rest.is_empty() {
        return Ok(HELP.to_owned());
    }
    if cmd == "--version" && rest.is_empty() {
        return Ok(format!("mn-train {}", env!("CARGO_PKG_VERSION")));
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
    let scratch = std::env::temp_dir().join("mn-nexus-scratch");
    let _ = std::fs::remove_dir_all(&scratch);
    let result = nexus_execute_inner(cmd, rest, &scratch);
    let _ = nexus::cleanup_scratch(&scratch);
    result
}

fn nexus_execute_inner(cmd: &str, rest: &[String], scratch: &Path) -> Result<String, Failure> {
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
    let loss =
        nexus::train(&mut state, &dataset.documents, &cfg, backend, scratch).map_err(failed)?;
    let bytes = state.to_mnmf().map_err(failed)?;
    std::fs::write(output, &bytes).map_err(|e| failed(format!("{}: {e}", output.display())))?;
    Ok(format!("step={} loss={loss}", state.step))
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
        "nano-train" => &["--steps", "--seed", "--rate", "--size", "--backend"],
        "nano-resume" => &["--steps", "--rate", "--backend"],
        "nano-generate" => &["--bytes", "--temperature", "--top-k", "--top-p", "--seed"],
        _ => &["--backend"],
    };
    let opts = Options::parse(flags, allowed)?;
    let backend = match opts.0.get("--backend").copied().unwrap_or("cpu") {
        "cpu" => nano::NanoBackend::Cpu,
        "cuda" => nano::NanoBackend::Cuda {
            worker: std::env::var_os("MN_CUDA_WORKER")
                .map(std::path::PathBuf::from)
                .ok_or_else(|| failed("--backend cuda needs MN_CUDA_WORKER".into()))?,
        },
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
    let write_atomic = |out: &str, bytes: &[u8]| -> Result<(), Failure> {
        let mut tmp = std::path::PathBuf::from(out);
        tmp.set_extension("mn.tmp");
        std::fs::write(&tmp, bytes).map_err(|e| failed(format!("{}: {e}", tmp.display())))?;
        std::fs::rename(&tmp, out).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            failed(format!("{}: {e}", out))
        })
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
            let mut state = nano::NanoState::new(seed, cfg).map_err(failed)?;
            let loss = nano::train_on(&mut state, &docs, steps, rate, &backend).map_err(failed)?;
            let bytes = state.to_mnmf().map_err(failed)?;
            write_atomic(&paths[1], &bytes)?;
            Ok(format!(
                "step={} loss={loss} params={}",
                state.step,
                state.param_count()
            ))
        }
        "nano-resume" => {
            let input =
                std::fs::read(&paths[0]).map_err(|e| failed(format!("{}: {e}", paths[0])))?;
            let mut state = nano::NanoState::from_mnmf(&input).map_err(failed)?;
            let docs = load_docs(&paths[2])?;
            let loss = nano::train_on(&mut state, &docs, steps, rate, &backend).map_err(failed)?;
            let bytes = state.to_mnmf().map_err(failed)?;
            write_atomic(&paths[1], &bytes)?;
            Ok(format!(
                "step={} loss={loss} params={}",
                state.step,
                state.param_count()
            ))
        }
        "nano-generate" => {
            let input =
                std::fs::read(&paths[0]).map_err(|e| failed(format!("{}: {e}", paths[0])))?;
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
            let input =
                std::fs::read(&paths[0]).map_err(|e| failed(format!("{}: {e}", paths[0])))?;
            let state = nano::NanoState::from_mnmf(&input).map_err(failed)?;
            let docs = load_docs(&paths[1])?;
            let loss = nano::evaluate_on(&state, &docs, &backend).map_err(failed)?;
            Ok(format!("loss={loss} params={}", state.param_count()))
        }
    }
}

fn read_state(path: &Path) -> Result<nexus::NexusState, Failure> {
    let bytes = std::fs::read(path).map_err(|e| failed(format!("{}: {e}", path.display())))?;
    nexus::NexusState::from_mnmf(&bytes).map_err(failed)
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
        "qat" => &["--scheme", "--group", "--steps", "--rate", "--backend"],
        _ => &["--steps", "--rate", "--seed", "--backend"],
    };
    let opts = Options::parse(flags, allowed)?;
    let backend = opts.backend()?;
    let scheme = opts.0.get("--scheme").copied().unwrap_or("int8");
    let scheme = posttrain::QuantScheme::parse(scheme)
        .ok_or_else(|| usage("scheme must be int8|int4|int8g|ternary"))?;
    let group = opts.number::<usize>("--group", 4)?;
    if group == 0 {
        return Err(usage("group must be positive"));
    }
    let mut state = read_state(input)?;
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
        let mut model =
            mn_core::model_format::read_model(&read_state_bytes(input)?, &[nexus::ARCH])
                .map_err(|e| failed(e.to_string()))?;
        model.tensors.retain(|t| t.name != "weights");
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
        std::fs::write(output, &bytes).map_err(|e| failed(format!("{}: {e}", output.display())))?;
        // Honest accounting: MNMF v1 stores f64 only, so the file holds
        // dequantized weights; payload_bytes is the would-be packed size.
        return Ok(format!(
            "scheme={} bits_per_param={:.3} payload_bytes={} file_bytes={} (MNMF v1 f64 dequantized; packed payload not stored)",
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
        let loss = posttrain::train_qat(
            &mut state,
            &dataset.documents,
            &cfg,
            backend,
            scheme,
            group,
            ROWS,
            COLS,
        )
        .map_err(failed)?;
        let bytes = state.to_mnmf().map_err(failed)?;
        std::fs::write(output, &bytes).map_err(|e| failed(format!("{}: {e}", output.display())))?;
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
    std::fs::write(output, &bytes).map_err(|e| failed(format!("{}: {e}", output.display())))?;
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

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os()
        .skip(1)
        .map(|a| a.into_string())
        .collect::<Result<_, _>>()
        .unwrap_or_default();
    match execute(&args) {
        Ok(message) => {
            println!("{message}");
            ExitCode::SUCCESS
        }
        Err((code, message)) => {
            eprintln!("{message}");
            ExitCode::from(code)
        }
    }
}
