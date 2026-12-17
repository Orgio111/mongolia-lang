use mn_core::{engine, frontend::project::Sources};

fn run(body: &str) -> Vec<f64> {
    run_source(&format!(
        "import std::ai::bitlinear as b; import std::collections as c; fn main(){{{body}}}"
    ))
}

fn run_source(source: &str) -> Vec<f64> {
    let program = Sources::default()
        .parse(source.to_owned(), |path| {
            Err(format!("unexpected external module: {path}"))
        })
        .unwrap();
    let checked = engine::validate(&program).unwrap();
    let out = checked.run().unwrap();
    assert_eq!(
        out,
        checked
            .mir()
            .unwrap()
            .compile(false)
            .unwrap()
            .run()
            .unwrap()
    );
    out.lines().map(|s| s.parse().unwrap()).collect()
}

#[test]
fn bilingual_import_parity() {
    let english = run_source("import std::ai::bitlinear as b; fn main(){print(b::tiny_loss(1));}");
    let mongolian =
        run_source("импорт std::ai::bitlinear гэж сан; функц main(){хэвлэх(сан::tiny_loss(1));}");
    assert_eq!(english, mongolian);
}

#[test]
fn quantization_and_ste() {
    let values = run(
        "print(b::activation_code(0.0,0.0)); print(b::activation_code(0.5,1.0));
        print(b::activation_code(-0.5,1.0)); print(b::activation_code(4.0,1.0));
        print(b::ternary(-0.5,1.0)); print(b::ternary(0.49,1.0)); print(b::ternary(0.5,1.0));
        print(b::linear(1.0,0.5,0.0,0.0)); print(b::ste_update(0.0,0.5,0.25));",
    );
    assert_eq!(values, [0., 64., -64., 127., -1., 0., 1., 0., -0.125]);
}

#[test]
fn causal_prefix_and_empty_batch() {
    let v = run("print(b::logit(c::vector([0,1,0]),1,1.0,-1.0));
        print(b::logit(c::vector([0,1,1,1]),1,1.0,-1.0));
        print(b::loss(c::vector([0,1]),1.0,-1.0));");
    assert_eq!(v[0], v[1]);
    assert!((v[0] - 191. / 127.).abs() < 1e-10);
    assert_eq!(v[2], 0.);
}

#[test]
fn extreme_logits_keep_loss_and_sigmoid_finite() {
    // With the older tap zeroed, the first weight yields logits of ±1000.
    let v = run("print(b::loss(c::vector([0,1,0]),2000.0,0.0));
        print(b::loss(c::vector([0,0,1]),2000.0,0.0));
        print(b::loss(c::vector([0,1,1]),2000.0,0.0));
        print(b::loss(c::vector([0,0,0]),2000.0,0.0));
        print(b::sigmoid(-1000.0)); print(b::sigmoid(1000.0));");
    for (actual, expected) in v.iter().zip([1000., 1000., 0., 0., 0., 1.]) {
        assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
    }
}

#[test]
fn tiny_training_matches_balanced_sequence_reference() {
    let v = run("print(b::tiny_loss(0)); print(b::tiny_loss(1)); print(b::tiny_loss(8)); print(b::tiny_loss(8));");
    println!(
        "tiny BCE: step 0 = {}, step 1 = {}, step 8 = {}",
        v[0], v[1], v[2]
    );
    assert!(v[0] > v[1] && v[1] > v[2]);
    assert_eq!(v[2], v[3]);
    // The current tap cancels in each balanced batch. The older tap has
    // dequantized weight w/2 and always points opposite to the label.
    let x: f64 = 64. / 127.;
    let mut w: f64 = 0.1;
    for step in 0..=8 {
        let odds = (w * x / 2.).exp();
        if let Some(i) = [0, 1, 8].iter().position(|&s| s == step) {
            assert!((v[i] - odds.ln_1p()).abs() < 1e-10);
        }
        w -= x * odds / (1. + odds);
    }
}
