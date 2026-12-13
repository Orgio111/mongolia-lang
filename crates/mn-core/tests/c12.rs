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
    assert_eq!(checked.run().unwrap(), expected, "reference runtime");

    let mir = checked.mir().unwrap();
    for optimize in [false, true] {
        let executable = mir.compile(optimize).unwrap();
        assert_eq!(executable.run().unwrap(), expected, "optimize={optimize}");
        let encoded = executable.encode().unwrap();
        assert_eq!(
            Executable::decode(&encoded).unwrap().run().unwrap(),
            expected,
            "round trip optimize={optimize}"
        );
    }
}

fn reject(source: &str, code: &str) {
    let error = parse_source(source)
        .and_then(|program| engine::check(&program))
        .expect_err("source must be rejected");
    assert_eq!(error.code, code, "unexpected diagnostic: {error:?}");
}

#[test]
fn scalar_derivative_modes_have_reference_vm_and_mnbc_parity() {
    parity(
        "fn square(x:f64)->f64{return x*x;}fn main(){print(grad(square)(3.0));print(jvp(square)(3.0,2.0));print(vjp(square)(3.0,0.5));}",
        "6.0\n12.0\n3.0\n",
    );
}

#[test]
fn english_and_mongolian_derivative_aliases_are_semantically_identical() {
    let english =
        "fn square(x:f64)->f64{return x*x;}fn main(){print(grad(square)(3.0));print(jvp(square)(3.0,2.0));print(vjp(square)(3.0,0.5));}";
    let mongolian = "функц квадрат(х:бодит64)->бодит64{буцаах х*х;}функц main(){хэвлэх(уламжлал(квадрат)(3.0));хэвлэх(шүргэгч(квадрат)(3.0,2.0));хэвлэх(хосшүргэгч(квадрат)(3.0,0.5));}";
    let expected = "6.0\n12.0\n3.0\n";
    parity(english, expected);
    parity(mongolian, expected);
}

#[test]
fn tensor_grad_jvp_and_vjp_preserve_static_shape_and_backend_parity() {
    parity(
        "import std::tensor as t;fn loss(x:Tensor<f64,[1,2]>)->f64{return t::sum(x*x);}fn main(){print(grad(loss)([[3.0,4.0]]));print(jvp(loss)([[3.0,4.0]],[[2.0,1.0]]));print(vjp(loss)([[3.0,4.0]],0.5));}",
        "[[6.0, 8.0]]\n20.0\n[[3.0, 4.0]]\n",
    );
}

#[test]
fn repeated_and_disconnected_graph_edges_have_defined_derivatives() {
    parity(
        "import std::tensor as t;fn cells(x:f64)->Tensor<f64,[2,2]>{return [[x,x*x],[2.0,-x]];}fn constant(x:Tensor<f64,[1,2]>)->f64{return 4.0;}fn main(){print(jvp(cells)(2.0,0.25));print(vjp(cells)(2.0,[[3.0,4.0],[5.0,6.0]]));print(grad(constant)([[2.0,3.0]]));}",
        "[[0.25, 1.0], [0.0, -0.25]]\n13.0\n[[0.0, 0.0]]\n",
    );
}

#[test]
fn unsupported_ad_targets_and_bad_seeds_fail_before_execution() {
    reject(
        "fn f(x:i64)->i64{return x;}fn main(){print(grad(f)(1));}",
        "E_AD",
    );
    reject(
        "fn f(x:f64)->Tensor<f64,[1,1]>{return [[x]];}fn main(){print(grad(f)(2.0));}",
        "E_AD",
    );
    reject(
        "fn f(x:f64)->f64{return f(x);}fn main(){print(grad(f)(1.0));}",
        "E_AD",
    );
    reject(
        "fn f(x:f64)->f64{print(x);return x;}fn main(){print(grad(f)(2.0));}",
        "E_AD",
    );
    reject(
        "fn f(x:f64)->f64{return x;}fn main(){print(vjp(f)(1.0,true));}",
        "E_TYPE",
    );
}

#[test]
fn derivative_expansion_remains_bounded() {
    let mut functions = vec!["fn g0(x:f64)->f64{return x*x; }".to_owned()];
    for i in 1..19 {
        functions.push(format!(
            "fn g{i}(x:f64)->f64{{return g{i_minus}(x)+g{i_minus}(x);}}",
            i_minus = i - 1
        ));
    }
    let source = format!(
        "{}fn loss(x:f64)->f64{{return g18(x);}}fn main(){{print(grad(loss)(1.0));}}",
        functions.join("")
    );
    reject(&source, "E_LIMIT");
}
