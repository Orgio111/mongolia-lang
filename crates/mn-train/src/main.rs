#![forbid(unsafe_code)]
mod dataset;
mod io;
mod model;
mod nexus;
mod optim;

use io::Dataset;
use optim::{Algorithm, State};
use std::{collections::HashMap, env, path::Path, process::ExitCode, str::FromStr};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Backend {
    Interpreter,
    Vm,
}

type Failure = (u8, String);
const HELP: &str = "mn-train train DATA OUTPUT [--steps N] [--batch N] [--seed N] [--optimizer sgd|adam|adamw] [--rate R] [--backend interpreter|vm]\nmn-train resume INPUT OUTPUT [--steps N] [--backend interpreter|vm]\nmn-train eval MODEL DATA [--backend interpreter|vm]\nmn-train inspect MODEL\nmn-train nexus-train DATA OUTPUT [--steps N] [--seed N] [--rate R] [--patch 1..32] [--backend interpreter|vm]\nmn-train nexus-resume INPUT OUTPUT DATA [--steps N] [--rate R] [--backend interpreter|vm]\nmn-train nexus-eval MODEL DATA [--backend interpreter|vm]\nmn-train dataset-info PATH [--jsonl]";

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
