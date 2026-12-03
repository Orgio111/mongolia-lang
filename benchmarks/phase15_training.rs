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

fn main() {
    let args: Vec<_> = env::args().collect();
    let path = Path::new(&args[2]);
    let data = io::Dataset::load(path).unwrap();
    if args[1] == "load" {
        let start = Instant::now();
        for _ in 0..256 {
            black_box(io::Dataset::load(black_box(path)).unwrap());
        }
        println!("{}", start.elapsed().as_nanos() as f64 / 256.0);
        return;
    }
    let backend = match args[1].as_str() {
        "interpreter" => Backend::Interpreter,
        "vm" => Backend::Vm,
        _ => panic!("unknown bench mode"),
    };
    let mut state = optim::State::new(optim::Algorithm::Adam, 0.02, 15003).unwrap();
    for i in 0..24 {
        let start = Instant::now();
        let rows = data.batch(state.step, 4).unwrap();
        let (_, grad) = model::batch(&state.weights, &rows, backend, true).unwrap();
        state.update(&grad).unwrap();
        let ns = start.elapsed().as_nanos();
        black_box(&state.weights);
        if i >= 4 {
            println!("{ns}");
        }
    }
}
