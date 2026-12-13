use mn_core::{
    engine::{self, machine::Executable},
    frontend::{self, project::Sources},
};

fn parse_source(source: &str) -> Result<frontend::Program, frontend::Error> {
    Sources::default().parse(source.to_owned(), |_| {
        Err("unexpected external module".into())
    })
}

fn parity(source: &str, expected: &str) {
    let program = parse_source(source).unwrap();
    let checked = engine::validate(&program).unwrap();
    assert_eq!(checked.run().unwrap(), expected, "reference: {source}");
    let mir = checked.mir().unwrap();
    for optimize in [false, true] {
        let executable = mir.compile(optimize).unwrap();
        assert_eq!(
            executable.run().unwrap(),
            expected,
            "vm opt={optimize}: {source}"
        );
        let encoded = executable.encode().unwrap();
        assert_eq!(
            Executable::decode(&encoded).unwrap().run().unwrap(),
            expected,
            "mnbc opt={optimize}: {source}"
        );
    }
}

fn parse_num(out: &str) -> f64 {
    out.trim().parse().unwrap()
}

#[test]
fn math_builtins_match_std_f64() {
    parity(
        "import std::math as m;fn main(){print(m::exp(0.0));print(m::log(1.0));print(m::sqrt(4.0));}",
        "1.0\n0.0\n2.0\n",
    );
    let p = parse_source("import std::math as m;fn main(){print(m::exp(1.0));print(m::sqrt(2.0));print(m::log(2.718281828459045));}").unwrap();
    let checked = engine::validate(&p).unwrap();
    let out = checked.run().unwrap();
    let lines: Vec<&str> = out.lines().collect();
    assert!((parse_num(lines[0]) - 1.0f64.exp()).abs() < 1e-12);
    assert!((parse_num(lines[1]) - 2.0f64.sqrt()).abs() < 1e-12);
    assert!((parse_num(lines[2]) - 1.0).abs() < 1e-12);
}

#[test]
fn math_builtins_require_mnbc8() {
    let p = parse_source("import std::math as m;fn main(){print(m::exp(0.0));}").unwrap();
    let enc = engine::validate(&p)
        .unwrap()
        .mir()
        .unwrap()
        .compile(false)
        .unwrap()
        .encode()
        .unwrap();
    assert_eq!(&enc[..6], b"MNBC\x08\x00");
    let p = parse_source("fn main(){print(1);}").unwrap();
    let enc = engine::validate(&p)
        .unwrap()
        .mir()
        .unwrap()
        .compile(false)
        .unwrap()
        .encode()
        .unwrap();
    assert!(enc[4] < 8);
}

#[test]
fn wrong_argument_type_rejected() {
    match parse_source("import std::math as m;fn main(){print(m::exp(1));}") {
        Err(e) => assert_eq!(e.code, "E_TYPE"),
        Ok(p) => match engine::validate(&p) {
            Ok(_) => panic!("expected E_TYPE"),
            Err(e) => assert_eq!(e.code, "E_TYPE"),
        },
    }
}

#[test]
fn nn_activations_match_reference_values() {
    // sigmoid(0)=0.5, silu(0)=0, tanh(0)=0 (exact)
    parity(
        "import std::nn as nn;fn main(){print(nn::sigmoid(0.0));print(nn::silu(0.0));print(nn::tanh(0.0));}",
        "0.5\n0.0\n0.0\n",
    );
    let p = parse_source("import std::nn as nn;fn main(){print(nn::sigmoid(1.0));print(nn::silu(1.0));print(nn::tanh(1.0));print(nn::sigmoid(-2.0));}").unwrap();
    let checked = engine::validate(&p).unwrap();
    let out = checked.run().unwrap();
    let lines: Vec<&str> = out.lines().collect();
    let sig = |x: f64| 1.0 / (1.0 + (-x).exp());
    assert!((parse_num(lines[0]) - sig(1.0)).abs() < 1e-12, "sigmoid(1)");
    assert!(
        (parse_num(lines[1]) - 1.0 * sig(1.0)).abs() < 1e-12,
        "silu(1)"
    );
    assert!(
        (parse_num(lines[2]) - 1.0f64.tanh()).abs() < 1e-12,
        "tanh(1)"
    );
    assert!(
        (parse_num(lines[3]) - sig(-2.0)).abs() < 1e-12,
        "sigmoid(-2)"
    );
    // VM parity on non-zero values
    let mir = checked.mir().unwrap();
    let vm = mir.compile(false).unwrap().run().unwrap();
    assert_eq!(vm, checked.run().unwrap());
}

#[test]
fn mongolian_alias_math() {
    parity(
        "импорт std::math гэж м;функц main(){хэвлэх(м::exp(0.0));хэвлэх(м::sqrt(9.0));}",
        "1.0\n3.0\n",
    );
}
