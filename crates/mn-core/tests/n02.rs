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
    assert_eq!(
        checked.run().unwrap(),
        expected,
        "reference runtime: {source}"
    );
    let mir = checked.mir().unwrap();
    for optimize in [false, true] {
        let executable = mir.compile(optimize).unwrap();
        assert_eq!(
            executable.run().unwrap(),
            expected,
            "vm optimize={optimize}: {source}"
        );
        // Dynamic tensor MNBC 11 round trip must hold in both modes.
        if optimize {
            let encoded = executable.encode().unwrap();
            if encoded[4] == 11 {
                assert_eq!(
                    Executable::decode(&encoded).unwrap().run().unwrap(),
                    expected,
                    "mnbc11 round trip: {source}"
                );
            }
        }
    }
}

fn runtime_reject(source: &str, code: &str) {
    let program = parse_source(source).unwrap();
    let checked = engine::validate(&program).unwrap();
    let interp = checked.run().unwrap_err();
    assert_eq!(interp.code, code, "interpreter for {source}: {interp:?}");
    let executable = checked.mir().unwrap().compile(false).unwrap();
    let vm = executable.run().unwrap_err();
    assert_eq!(vm.code, code, "vm for {source}: {vm:?}");
}

#[test]
fn dyn_from_literal_and_shape_builtins() {
    parity(
        "import std::tensor as t;fn main(){let a=[[1.0,2.0,3.0],[4.0,5.0,6.0]];let d=t::dyn(a);print(t::rank(d));print(t::numel(d));print(t::dim(d,0));print(t::dim(d,1));print(t::rows(d));print(t::cols(d));}",
        "2\n6\n2\n3\n2\n3\n",
    );
    parity(
        "import std::tensor as t;fn main(){let a=[[1.0,2.0],[3.0,4.0]];let d=t::dyn(a);let s=t::dyn([[0.0],[0.0],[0.0],[0.0]]);let r=t::reshape(d,s);print(r);}",
        "[[1.0], [2.0], [3.0], [4.0]]\n",
    );
    // Reshape reads only the template tensor's shape; its values are ignored.
    // Source literals are rank-2 only, so a rank-1 shape cannot be built
    // from .mn source today; rank-1 TensorDyn is covered via host Arg
    // in tests/runtime_args.rs. Keep source-level reshape at rank-2.
    parity(
        "import std::tensor as t;fn main(){let a=[[1.0,2.0],[3.0,4.0]];let d=t::dyn(a);let s=t::dyn([[99.0],[88.0],[77.0],[66.0]]);let r=t::reshape(d,s);print(r);print(t::rank(r));print(t::numel(r));}",
        "[[1.0], [2.0], [3.0], [4.0]]\n2\n4\n",
    );
}

#[test]
fn dyn_view_transpose_print_and_cow() {
    // Transposed print exercises the stride handling in values.rs.
    parity(
        "import std::tensor as t;fn main(){let a=[[1.0,2.0,3.0],[4.0,5.0,6.0]];let d=t::dyn(a);let t=t::transpose(d);print(t);let v=t::view(d,1,1);print(v);let w=t::set(v,0,99.0);print(w);print(v);}",
        "[[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]\n[[4.0, 5.0, 6.0]]\n[[99.0, 5.0, 6.0]]\n[[4.0, 5.0, 6.0]]\n",
    );
}

#[test]
fn dyn_get_sum_and_arithmetic() {
    parity(
        "import std::tensor as t;fn main(){let a=[[1.0,2.0],[3.0,4.0]];let d=t::dyn(a);print(t::get(d,2));print(t::sum(d));print(t::transpose(d)@d);let e=t::set(d,0,10.0);print(e);}",
        "3.0\n10.0\n[[10.0, 14.0], [14.0, 20.0]]\n[[10.0, 2.0], [3.0, 4.0]]\n",
    );
}

#[test]
fn dyn_bilingual_alias_parity() {
    // Mongolian Тензор maps to Tensor in the lexer; t::* paths are
    // shared canonical names. Semantics must be identical.
    parity(
        "import std::tensor as t;функц main(){хувьсагч а:Тензор<f64,[2,2]>=[[1.0,2.0],[3.0,4.0]];хувьсагч d=t::dyn(а);хэвлэх(t::rank(d));хэвлэх(t::get(d,3));}",
        "2\n4.0\n",
    );
}

#[test]
fn dyn_runtime_shape_errors_both_backends() {
    runtime_reject(
        "import std::tensor as t;fn main(){let a=[[1.0,2.0],[3.0,4.0]];let d=t::dyn(a);let s=t::dyn([[0.0],[0.0],[0.0]]);let r=t::reshape(d,s);print(r);}",
        "E_SHAPE",
    );
    runtime_reject(
        "import std::tensor as t;fn main(){let a=[[1.0,2.0],[3.0,4.0]];let d=t::dyn(a);print(t::get(d,9));}",
        "E_SHAPE",
    );
    runtime_reject(
        "import std::tensor as t;fn main(){let a=[[1.0,2.0],[3.0,4.0]];let d=t::dyn(a);let v=t::view(d,1,2);print(v);}",
        "E_SHAPE",
    );
    runtime_reject(
        "import std::tensor as t;fn main(){let a=[[1.0,2.0],[3.0,4.0]];let d=t::dyn(a);let e=t::dyn([[1.0],[2.0],[3.0]]);print(d@e);}",
        "E_SHAPE",
    );
    runtime_reject(
        "import std::tensor as t;fn main(){let a=[[1.0,2.0],[3.0,4.0]];let d=t::dyn(a);let e=t::dyn([[1.0],[2.0],[3.0]]);print(d+e);}",
        "E_SHAPE",
    );
    runtime_reject(
        "import std::tensor as t;fn main(){let a=[[1.0,2.0,3.0],[4.0,5.0,6.0]];let d=t::dyn(a);let s=t::dyn([[0.0],[0.0],[0.0],[0.0],[0.0],[0.0]]);let r=t::reshape(d,s);print(t::dim(r,2));}",
        "E_SHAPE",
    );
}

#[test]
fn dyn_requires_mnbc11_and_never_downgrades() {
    let source = "import std::tensor as t;fn main(){let a=[[1.0,2.0],[3.0,4.0]];let d=t::dyn(a);print(t::rank(d));}";
    let p = parse_source(source).unwrap();
    let checked = engine::validate(&p).unwrap();
    let enc = checked
        .mir()
        .unwrap()
        .compile(false)
        .unwrap()
        .encode()
        .unwrap();
    assert_eq!(&enc[..6], b"MNBC\x0b\x00");
    assert_eq!(Executable::decode(&enc).unwrap().run().unwrap(), "2\n");
    // Legacy MNBC10 header on v11 image must be rejected.
    let mut bytes = enc.clone();
    bytes[4] = 10;
    assert!(Executable::decode(&bytes).is_err());
    assert!(Executable::decode(&enc[..enc.len() - 1]).is_err());
}

#[test]
fn dyn_parameter_type_and_move() {
    parity(
        "import std::tensor as t;fn f(x:Tensor<f64,[]>)->i64{return t::rank(x);} fn main(){let a=[[1.0,2.0],[3.0,4.0]];let d=t::dyn(a);print(f(d));}",
        "2\n",
    );
    parity(
        "import std::tensor as t;fn main(){let a=[[1.0,2.0],[3.0,4.0]];let d=t::dyn(a);print(t::get(move d,0));}",
        "1.0\n",
    );
}

// Source-visible immutability: set returns a new value, base binding intact.
#[test]
fn dyn_set_leaves_base_unchanged() {
    parity(
        "import std::tensor as t;fn main(){let a=[[1.0,2.0],[3.0,4.0]];let d=t::dyn(a);let e=t::set(d,1,42.0);print(d);print(e);}",
        "[[1.0, 2.0], [3.0, 4.0]]\n[[1.0, 42.0], [3.0, 4.0]]\n",
    );
}
