use mn_core::{
    engine,
    frontend::{self, project::Sources},
};

fn parse_source(source: &str) -> Result<frontend::Program, frontend::Error> {
    Sources::default().parse(source.to_owned(), |_| {
        Err("unexpected external module".into())
    })
}

fn run(source: &str) -> String {
    let program = parse_source(source).unwrap();
    let checked = engine::validate(&program).unwrap();
    checked.run().unwrap()
}

fn run_mir(source: &str) -> String {
    let program = parse_source(source).unwrap();
    let checked = engine::validate(&program).unwrap();
    checked
        .mir()
        .unwrap()
        .compile(false)
        .unwrap()
        .run()
        .unwrap()
}

#[test]
fn byte_alphabet_constants_and_predicates() {
    let out = run(
        "import std::ai::byte as b;fn main(){print(b::alphabet_size());print(b::byte_count());print(b::bos());print(b::is_byte(0));print(b::is_byte(255));print(b::is_byte(256));print(b::is_valid_id(263));print(b::is_valid_id(264));print(b::is_valid_id(-1));}",
    );
    assert_eq!(
        out,
        "264\n256\n256\ntrue\ntrue\nfalse\ntrue\nfalse\nfalse\n"
    );
    // VM parity on the same program
    let out_vm = run_mir(
        "import std::ai::byte as b;fn main(){print(b::alphabet_size());print(b::is_byte(260));print(b::pad());}",
    );
    assert_eq!(out_vm, "264\nfalse\n258\n");
}

#[test]
fn reflex_gru_cell_and_fold_are_deterministic() {
    let src = "import std::ai::reflex as r;import std::collections as c;fn main(){print(r::embed(65));print(r::gru_cell(0.5,0.0,1.0,1.0,1.0,0.5,0.5,0.5,0.0,0.0,0.0));print(r::fold(c::vector([65,66,67]),0.0,1.0,1.0,1.0,0.5,0.5,0.5,0.0,0.0,0.0));}";
    let out = run(src);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 3);
    // embed(65) must be in (-1,1)
    let e: f64 = lines[0].parse().unwrap();
    assert!(e > -1.0 && e < 1.0, "embed out of range: {e}");
    // GRU cell with h=0: n = tanh(0.5), z = sigmoid(0.5); h' = (1-z)*n
    let sig = 1.0 / (1.0 + (-0.5f64).exp());
    let want = (1.0 - sig) * 0.5f64.tanh();
    let got: f64 = lines[1].parse().unwrap();
    assert!(
        (got - want).abs() < 1e-12,
        "gru cell: got {got} want {want}"
    );
    // fold must be finite and reproducible
    let h: f64 = lines[2].parse().unwrap();
    assert!(h.is_finite());
    assert_eq!(run(src), out, "fold must be deterministic");
}

#[test]
fn global_fixed_patch_context_is_causal() {
    // Causality: context at patch t must not change when later bytes change.
    let base = "import std::ai::global as g;import std::collections as c;fn main(){print(g::patch_count(20,8));print(g::patch_latent(c::vector([65,66,67,68,69,70,71,72]),0,8));print(g::context_at(c::vector([65,66,67,68,69,70,71,72]),0,8));}";
    let changed_future = "import std::ai::global as g;import std::collections as c;fn main(){print(g::patch_count(24,8));print(g::patch_latent(c::vector([65,66,67,68,69,70,71,72,90,91,92,93]),0,8));print(g::context_at(c::vector([65,66,67,68,69,70,71,72,90,91,92,93]),0,8));}";
    let a = run(base);
    let b = run(changed_future);
    let la: Vec<&str> = a.lines().collect();
    let lb: Vec<&str> = b.lines().collect();
    assert_eq!(la[0], "3"); // ceil(20/8)
    assert_eq!(lb[0], "3"); // ceil(24/8)
                            // patch 0 latent and context identical despite different future bytes
    assert_eq!(la[1], lb[1], "patch 0 latent leaked future bytes");
    assert_eq!(la[2], lb[2], "patch 0 context leaked future bytes");
    // next_score finite
    let out = run("import std::ai::global as g;import std::collections as c;fn main(){print(g::next_score(c::vector([65,66]),0,8));}");
    let v: f64 = out.trim().parse().unwrap();
    assert!(v.is_finite());
}

#[test]
fn nexus_pipeline_runs_end_to_end_in_mongolia() {
    // N13 raw-byte baseline shape: byte alphabet check -> reflex fold ->
    // global patch context, all in Mongolia source, VM parity.
    let src = "import std::ai::byte as b;import std::ai::reflex as r;import std::ai::global as g;import std::collections as c;fn main(){let v=c::vector([104,105]);print(b::is_valid_id(104));print(r::fold(v,0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.0,0.0,0.1));print(g::patch_count(c::len(v),g::patch_size()));}";
    let interp = run(src);
    let vm = run_mir(src);
    assert_eq!(interp, vm, "interpreter/VM divergence");
    let lines: Vec<&str> = interp.lines().collect();
    assert_eq!(lines[0], "true");
    assert_eq!(lines[2], "1");
    let h: f64 = lines[1].parse().unwrap();
    assert!(h.is_finite() && h.abs() < 10.0);
}
