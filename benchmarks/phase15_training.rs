//! In-process timing harness for the exact dataset loader and training step.
#![allow(dead_code)]
#[path = "../crates/mn-train/src/io.rs"]
mod io;
#[path = "../crates/mn-train/src/model.rs"]
mod model;
#[path = "../crates/mn-train/src/optim.rs"]
mod optim;

use std::{env, hint::black_box, path::Path, time::Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Interpreter,
    Vm,
}

fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 3 {
        return Err(format!(
            "usage: {} MODE DATASET",
            args.first().map_or("phase15_training", String::as_str)
        ));
    }
    let mode = args[1].as_str();
    let path = Path::new(&args[2]);
    let data = io::Dataset::load(path)?;
    if mode == "load" {
        let start = Instant::now();
        for _ in 0..256 {
            black_box(io::Dataset::load(black_box(path))?);
        }
        println!("{}", start.elapsed().as_nanos() as f64 / 256.0);
        return Ok(());
    }
    let backend = match mode {
        "interpreter" => Backend::Interpreter,
        "vm" => Backend::Vm,
        _ => return Err(format!("unknown bench mode: {mode}")),
    };
    let mut state = optim::State::new(optim::Algorithm::Adam, 0.02, 15003)?;
    for i in 0..24 {
        let start = Instant::now();
        let rows = data.batch(state.step, 4)?;
        let (_, grad) = model::batch(&state.weights, &rows, backend, true)?;
        state.update(&grad)?;
        let ns = start.elapsed().as_nanos();
        black_box(&state.weights);
        if i >= 4 {
            println!("{ns}");
        }
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("phase15 training benchmark: {error}");
        std::process::exit(2);
    }
}
