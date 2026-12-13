//! Bridge from finite training data to the CPU compiler and its native AD transform.
//!
//! The loss program is parsed and validated once per sample set. Weights
//! flow in as a runtime tensor argument (`Arg::TensorF64`); the sample
//! literals stay baked into the validated program because `nn::mlp` takes a
//! scalar input per sample and the language has no tensor indexing yet.
//! The interpreter backend calls the compiled graph directly per batch. The
//! VM backend has no parameterized entry point in MNBC, so it keeps the
//! historical per-batch source generation (parity-tested in this module).
use crate::Backend;
use mn_core::{engine, frontend::project::Sources};
use std::fmt::Write;

// Rust's Display for finite f64 emits a round-trippable fixed-point decimal.
// Mongolia additionally requires a decimal point to distinguish f64 from i64.
fn literal(x: f64) -> String {
    let mut number = x.to_string();
    if !number.contains('.') {
        number.push_str(".0");
    }
    number
}

/// Mongolia source for a fixed sample set: `loss(p)` plus an `entry(p)`
/// wrapper that prints loss and (optionally) gradient, matching the output
/// contract `parse_output` expects.
fn source(samples: &[(f64, f64)], gradients: bool) -> String {
    let mut src = String::from("import std::nn; fn loss(p:Tensor<f64,[7,1]>)->f64{let s0=0.0;");
    for (i, &(x, y)) in samples.iter().enumerate() {
        write!(
            src,
            "let s{}=s{i}+nn::squared_error(nn::mlp(p,{}),{});",
            i + 1,
            literal(x),
            literal(y)
        )
        .expect("String writer");
    }
    let count = samples.len();
    write!(src, "return s{count}/{count}.0;}}").expect("String writer");
    src.push_str("fn entry(p:Tensor<f64,[7,1]>){print(loss(p));");
    if gradients {
        src.push_str("print(grad(loss)(p));");
    }
    src.push('}');
    src.push_str("fn main(){}");
    src
}

/// Historical per-batch source for the VM path: `main` with literal weights.
fn source_vm(weights: &[f64; 7], samples: &[(f64, f64)], gradients: bool) -> String {
    let mut src = String::from("import std::nn; fn loss(p:Tensor<f64,[7,1]>)->f64{let s0=0.0;");
    for (i, &(x, y)) in samples.iter().enumerate() {
        write!(
            src,
            "let s{}=s{i}+nn::squared_error(nn::mlp(p,{}),{});",
            i + 1,
            literal(x),
            literal(y)
        )
        .expect("String writer");
    }
    let count = samples.len();
    write!(src, "return s{count}/{count}.0;}} fn main(){{let p=[").expect("String writer");
    for (index, w) in weights.iter().enumerate() {
        if index != 0 {
            src.push(',');
        }
        write!(src, "[{}]", literal(*w)).expect("String writer");
    }
    src.push_str("];print(loss(p));");
    if gradients {
        src.push_str("print(grad(loss)(p));");
    }
    src.push('}');
    src
}

fn finite_number(s: &str) -> Result<f64, String> {
    s.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| "model produced an invalid or nonfinite binary64 value".to_owned())
}

fn samples_finite(samples: &[(f64, f64)]) -> bool {
    samples.iter().all(|(x, y)| x.is_finite() && y.is_finite())
}

fn parse_output(output: &str, gradients: bool) -> Result<(f64, [f64; 7]), String> {
    let mut lines = output.lines();
    let loss = finite_number(lines.next().ok_or("missing batch loss")?)?;
    let mut gradient = [0.0; 7];
    if gradients {
        let column = lines
            .next()
            .and_then(|s| s.strip_prefix("[["))
            .and_then(|s| s.strip_suffix("]]"))
            .ok_or("invalid gradient tensor")?;
        let mut cells = column.split("], [");
        for g in &mut gradient {
            *g = finite_number(cells.next().ok_or("missing gradient cell")?)?;
        }
        if cells.next().is_some() {
            return Err("unexpected gradient shape".into());
        }
    }
    if lines.next().is_some() {
        return Err("unexpected model output".into());
    }
    Ok((loss, gradient))
}

/// Compile-once training graph for one fixed sample set + gradient mode.
///
/// The validated AST is leaked once (`Box::leak`) so the interpreter
/// `CheckedProgram<'static>` can be owned by this struct; the program is
/// small and fixed-size (<= 8 samples), so the one-time leak per graph is
/// bounded. The VM backend does not use the checked program.
pub(crate) struct BatchModel {
    backend: Backend,
    samples: Vec<(f64, f64)>,
    checked: Option<engine::CheckedProgram<'static>>,
}

impl BatchModel {
    pub(crate) fn new(
        samples: &[(f64, f64)],
        backend: Backend,
        gradients: bool,
    ) -> Result<Self, String> {
        if !(1..=8).contains(&samples.len()) {
            return Err("the model requires between one and eight samples per batch".into());
        }
        if !samples_finite(samples) {
            return Err("model inputs and weights must be finite".into());
        }
        let checked = if backend == Backend::Interpreter {
            let mut sources = Sources::default();
            let program: &'static mn_core::frontend::Program = Box::leak(Box::new(
                sources
                    .parse(source(samples, gradients), |_| {
                        Err("unexpected model import".to_string())
                    })
                    .map_err(|e| format!("{}: {}", e.code, e.detail))?,
            ));
            Some(engine::validate(program).map_err(|e| format!("{}: {}", e.code, e.detail))?)
        } else {
            None
        };
        Ok(Self {
            backend,
            samples: samples.to_vec(),
            checked,
        })
    }

    pub(crate) fn batch(
        &self,
        weights: &[f64; 7],
        gradients: bool,
    ) -> Result<(f64, [f64; 7]), String> {
        if weights.iter().any(|w| !w.is_finite()) {
            return Err("model inputs and weights must be finite".into());
        }
        match self.backend {
            Backend::Interpreter => {
                let checked = self.checked.as_ref().expect("interpreter graph");
                let output = checked
                    .call(
                        "entry",
                        &[engine::Arg::TensorF64 {
                            rows: 7,
                            cols: 1,
                            data: weights.to_vec(),
                        }],
                    )
                    .map_err(|e| format!("{}: {}", e.code, e.detail))?;
                parse_output(&output, gradients)
            }
            Backend::Vm => {
                let mut sources = Sources::default();
                let output = (|| -> Result<String, String> {
                    let ast = sources
                        .parse(source_vm(weights, &self.samples, gradients), |_| {
                            Err("unexpected model import".to_string())
                        })
                        .map_err(|e| format!("{}: {}", e.code, e.detail))?;
                    let checked =
                        engine::validate(&ast).map_err(|e| format!("{}: {}", e.code, e.detail))?;
                    checked
                        .mir()
                        .map_err(|e| format!("{}: {}", e.code, e.detail))?
                        .compile(true)
                        .map_err(|e| format!("{}: {}", e.code, e.detail))?
                        .run()
                        .map_err(|e| format!("{}: {}", e.code, e.detail))
                })()?;
                parse_output(&output, gradients)
            }
        }
    }
}

/// One-shot convenience wrapper (each call builds a fresh graph). Prefer
/// [`BatchModel`] in training loops.
pub(crate) fn batch(
    weights: &[f64; 7],
    samples: &[(f64, f64)],
    backend: Backend,
    gradients: bool,
) -> Result<(f64, [f64; 7]), String> {
    BatchModel::new(samples, backend, gradients)?.batch(weights, gradients)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_numbers_roundtrip_with_mongolia_grammar() {
        for x in [f64::from_bits(1), -0.0, f64::MIN_POSITIVE, 1e-50, f64::MAX] {
            let s = literal(x);
            assert!(s.contains('.') && !s.contains(['e', 'E']));
            assert_eq!(s.parse::<f64>().unwrap().to_bits(), x.to_bits());
        }
    }

    #[test]
    fn analytic_and_finite_difference_agree_across_backends() {
        let p = [0.5, -0.25, 0.75, 0.5, 1.25, -0.75, 0.25];
        let samples = [(-0.25, 0.5), (0.75, -0.5), (1.25, 0.75)];
        let objective = |p: &[f64; 7]| -> f64 {
            samples
                .iter()
                .map(|&(x, y)| {
                    (p[4] * (p[0] * x + p[1]).powi(2) + p[5] * (p[2] * x + p[3]).powi(2) + p[6] - y)
                        .powi(2)
                })
                .sum::<f64>()
                / samples.len() as f64
        };
        let (loss, g) = batch(&p, &samples, Backend::Interpreter, true).unwrap();
        assert_eq!((loss, g), batch(&p, &samples, Backend::Vm, true).unwrap());
        assert_eq!(loss, objective(&p));
        for i in 0..7 {
            let mut lo = p;
            let mut hi = p;
            lo[i] -= 1e-5;
            hi[i] += 1e-5;
            let expected = (objective(&hi) - objective(&lo)) / 2e-5;
            assert!(
                (expected - g[i]).abs() < 1e-8,
                "parameter {i}: {expected} vs {}",
                g[i]
            );
        }
        // compile-once reuse: second call with different weights on same graph
        let model = BatchModel::new(&samples, Backend::Interpreter, true).unwrap();
        let p2 = [1.0, 0.5, -0.5, 0.25, 0.75, -1.25, 0.0];
        let (loss2, g2) = model.batch(&p2, true).unwrap();
        assert_eq!(loss2, objective(&p2));
        assert_eq!(
            (loss2, g2),
            batch(&p2, &samples, Backend::Interpreter, true).unwrap()
        );
    }

    #[test]
    fn network_signatures_reject_wrong_shape_and_dtype() {
        for expression in [
            "nn::mlp([[1.0,2.0,3.0,4.0,5.0,6.0,7.0]], 1.0)",
            "nn::dense(1,1.0,0.0)",
        ] {
            let source = format!("import std::nn; fn main(){{print({expression});}}");
            let result = Sources::default()
                .parse(source, |_| Err("unexpected import".to_string()))
                .and_then(|program| engine::check(&program));
            assert!(result.is_err(), "{expression}");
        }
    }

    #[test]
    fn limits_and_nonfinite_values_are_recoverable() {
        let zeros = [0.0; 7];
        for backend in [Backend::Interpreter, Backend::Vm] {
            assert!(BatchModel::new(&[], backend, true).is_err());
            assert!(BatchModel::new(&[(0.0, 0.0); 9], backend, true).is_err());
            assert!(BatchModel::new(&[(f64::NAN, 0.0)], backend, false).is_err());
            assert!(batch(&[f64::INFINITY; 7], &[(1.0, 0.0)], backend, true).is_err());
            assert!(batch(&[f64::MAX; 7], &[(2.0, 0.0)], backend, true).is_err());
            let model = BatchModel::new(&[(0.0, 0.0); 8], backend, true).unwrap();
            assert_eq!(model.batch(&zeros, true).unwrap(), (0.0, zeros));
        }
    }
}
