//! In-process CPU probe, linked unchanged against either phase's release mn-core.
use mn_core::engine::validate;
use mn_core::frontend::{project::Sources, Program};
use std::{env, fs, hint::black_box, time::Instant};

fn parse(source: &str) -> Program {
    Sources::default()
        .parse(source.to_owned(), |name| {
            Err(format!("unexpected import {name}"))
        })
        .expect("valid benchmark source")
}

fn sample(samples: usize, mut operation: impl FnMut()) -> f64 {
    for _ in 0..10 {
        operation();
    }
    let start = Instant::now();
    for _ in 0..samples {
        operation();
    }
    start.elapsed().as_nanos() as f64 / samples as f64
}

fn main() {
    let source = fs::read_to_string(env::args().nth(1).expect("fixture")).expect("fixture data");
    let ast = parse(&source);
    let checked = validate(&ast).expect("valid program");
    let image = checked.mir().unwrap().compile(true).unwrap();
    let reference = checked.run().unwrap();
    assert_eq!(reference, image.run().unwrap());

    let validate_ns = sample(16, || {
        black_box(validate(black_box(&ast)).unwrap());
    });
    let compile_ns = sample(8, || {
        let ast = parse(black_box(&source));
        let checked = validate(&ast).unwrap();
        let bytes = checked
            .mir()
            .unwrap()
            .compile(true)
            .unwrap()
            .encode()
            .unwrap();
        black_box(bytes);
    });
    let interp_ns = sample(64, || {
        black_box(checked.run().unwrap());
    });
    let vm_ns = sample(64, || {
        black_box(image.run().unwrap());
    });

    let wire = image.encode().unwrap();
    let hir = checked.hir_dump();
    let hir_ops = hir.lines().filter(|line| line.contains(" : ")).count();
    let instructions = image
        .disassemble()
        .lines()
        .filter(|s| s.starts_with("  b"))
        .count();
    println!(
        "{validate_ns},{compile_ns},{interp_ns},{vm_ns},{hir_ops},{instructions},{}",
        wire.len()
    );
}
