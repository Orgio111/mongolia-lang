use mn_core::{
    engine::{self, machine::Executable},
    frontend::{project::Sources, Error, Program},
};

fn parse_source(source: &str) -> Result<Program, Error> {
    let mut sources = Sources::default();
    sources.parse(source.to_owned(), |_| {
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

fn reject(source: &str) {
    let result = parse_source(source).and_then(|program| engine::check(&program));
    let error = result.expect_err("unsupported ownership/control syntax must be rejected");
    assert!(
        !error.code.is_empty(),
        "diagnostics must retain a stable code"
    );
}

#[test]
fn nested_blocks_and_loop_iterations_restore_bindings() {
    parity(
        "import std::collections as c;fn main(){let outer=7;if true {let outer=8;print(outer);for item in c::range(2){let local=item;print(local);}}print(outer);}",
        "8\n0\n1\n7\n",
    );
    let error = parse_source(
        "import std::collections as c;fn main(){for item in c::range(1){let hidden=item;}print(hidden);}",
    )
    .and_then(|program| engine::check(&program))
    .unwrap_err();
    assert_eq!(error.code, "E_NAME");
}

#[test]
fn tensor_and_string_reads_preserve_independent_value_contract() {
    parity(
        "fn echo_text(value:string)->string{return value;}fn echo_tensor(value:Tensor<f64,[1,2]>)->Tensor<f64,[1,2]>{return value;}fn main(){let text=\"hello\";print(text);print(echo_text(text));let matrix=[[1.0,2.0]];print(matrix);print(echo_tensor(matrix));print(matrix);}",
        "hello\nhello\n[[1.0, 2.0]]\n[[1.0, 2.0]]\n[[1.0, 2.0]]\n",
    );
}

#[test]
fn collection_derivation_does_not_mutate_the_original_value() {
    parity(
        "import std::collections as c;fn main(){let original=c::vector([1,2]);let derived=c::push(original,3);print(c::sum(original));print(c::sum(derived));}",
        "3\n6\n",
    );
}

#[test]
fn unsupported_ownership_and_mutation_syntax_stays_controlled() {
    reject("fn main(){let mut value=1;print(value);}");
    reject("fn main(){while true {break;}}");
    reject("fn main(){loop {break;}}");
    reject("fn main(){const value=1;print(value);}");
}

#[test]
fn recursive_calls_and_nested_scope_returns_keep_backend_parity() {
    parity(
        "fn descend(value:i64)->i64{if value == 0 {return 0;}else{let next=value-1;return descend(next);}}fn main(){print(descend(4));}",
        "0\n",
    );
}
