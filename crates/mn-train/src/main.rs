#![forbid(unsafe_code)]
mod dataset;
mod io;
mod model;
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
const HELP: &str = "mn-train train DATA OUTPUT [--steps N] [--batch N] [--seed N] [--optimizer sgd|adam|adamw] [--rate R] [--backend interpreter|vm]\nmn-train resume INPUT OUTPUT [--steps N] [--backend interpreter|vm]\nmn-train eval MODEL DATA [--backend interpreter|vm]\nmn-train inspect MODEL";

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
