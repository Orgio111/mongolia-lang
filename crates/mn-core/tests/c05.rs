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

fn reject_code(source: &str, code: &str) {
    let error = parse_source(source)
        .and_then(|program| engine::check(&program))
        .expect_err("source must be rejected");
    assert_eq!(error.code, code, "unexpected diagnostic: {error:?}");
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
    reject("fn main(){loop {break;}}");
    reject("fn main(){const value=1;print(value);}");
    reject_code("fn main(){let value=1;value=2;}", "E_IMMUTABLE");
    reject_code("fn main(){let mut value=1;value=\"x\";}", "E_TYPE");
    reject_code("fn main(){break;}", "E_CONTROL");
    reject_code("fn main(){while 1 {break;}}", "E_TYPE");
}

#[test]
fn mutable_bindings_and_while_have_reference_vm_and_mnbc_parity() {
    // Counter with increment, decrement-side branches, break/continue.
    parity(
        "fn main(){let mut i=0;let mut acc=0;while i < 5 {i=i+1;if i == 3 {continue;}acc=acc+i;if acc > 8 {break;}}print(i);print(acc);}",
        "5\n12\n",
    );
    // Zero-trip while and assignment after the loop.
    parity(
        "fn main(){let mut n=0;while false {n=n+1;}n=42;print(n);}",
        "42\n",
    );
    // Nested while: inner break leaves the outer loop running.
    parity(
        "fn main(){let mut i=0;let mut total=0;while i < 3 {let mut j=0;j=j+1;while true {if j == 2 {break;}total=total+1;j=j+1;}i=i+1;}print(total);print(i);}",
        "3\n3\n",
    );
    // Immutable shadowing inside a branch does not touch the outer mut slot.
    parity(
        "fn main(){let mut x=1;if true {let x=2;print(x);}print(x);}",
        "2\n1\n",
    );
    // Mongolian aliases are semantically identical.
    parity(
        "функц main(){хувьсагч өөрчлөгдөх i=0;зуур i < 3 {i=i+1;}хэвлэх(i);}",
        "3\n",
    );
    // MNBC10 header for an assignment-bearing program.
    let program = parse_source("fn main(){let mut i=0;while i < 2 {i=i+1;}print(i);}").unwrap();
    let bytes = engine::validate(&program)
        .unwrap()
        .mir()
        .unwrap()
        .compile(false)
        .unwrap()
        .encode()
        .unwrap();
    assert_eq!(&bytes[..6], b"MNBC\x0a\x00");
    assert_eq!(Executable::decode(&bytes).unwrap().run().unwrap(), "2\n");
}

#[test]
fn recursive_calls_and_nested_scope_returns_keep_backend_parity() {
    parity(
        "fn descend(value:i64)->i64{if value == 0 {return 0;}else{let next=value-1;return descend(next);}}fn main(){print(descend(4));}",
        "0\n",
    );
}

#[test]
fn string_move_has_reference_vm_and_mnbc_parity() {
    let source = r#"fn main(){let text="hello";print(move text);}"#;
    let program = parse_source(source).unwrap();
    let checked = engine::validate(&program).unwrap();
    assert_eq!(checked.run().unwrap(), "hello\n");
    let mir = checked.mir().unwrap();
    for optimize in [false, true] {
        let executable = mir.compile(optimize).unwrap();
        let encoded = executable.encode().unwrap();
        assert_eq!(&encoded[..6], b"MNBC\x06\x00");
        assert_eq!(executable.run().unwrap(), "hello\n");
        assert_eq!(
            Executable::decode(&encoded).unwrap().run().unwrap(),
            "hello\n"
        );
    }
}

#[test]
fn tensor_move_has_reference_vm_and_mnbc_parity() {
    parity(
        "fn main(){let matrix=[[1.0,2.0]];print(move matrix);}",
        "[[1.0, 2.0]]\n",
    );
    let program = parse_source("fn main(){let matrix=[[1.0,2.0]];print(move matrix);}").unwrap();
    let bytes = engine::validate(&program)
        .unwrap()
        .mir()
        .unwrap()
        .compile(false)
        .unwrap()
        .encode()
        .unwrap();
    assert_eq!(&bytes[..6], b"MNBC\x06\x00");
}

#[test]
fn move_alias_argument_return_and_shadowing_are_checked() {
    parity(
        "fn echo(value:string)->string{return move value;}fn main(){let text=\"hello\";print(echo(move text));}",
        "hello\n",
    );
    parity(
        "fn make()->string{let text=\"hello\";return move text;}fn main(){print(make());}",
        "hello\n",
    );
    parity(
        "fn main(){let text=\"outer\";if true {let text=\"inner\";print(text);}print(move text);}",
        "inner\nouter\n",
    );
    parity(
        "fn unit()->(){return;}fn main(){let value=unit();print(value);}",
        "()\n",
    );
    parity(
        "функц main(){хувьсагч текст=\"сайн уу\";хэвлэх(шилжүүлэх текст);}",
        "сайн уу\n",
    );
}

#[test]
fn move_use_after_move_and_unsupported_forms_are_rejected() {
    reject_code(
        "fn main(){let text=\"hello\";print(move text);print(text);}",
        "E_MOVE",
    );
    reject_code(
        "fn main(){let text=\"hello\";print(move text);print(move text);}",
        "E_MOVE",
    );
    reject_code("fn main(){let value=1;print(move value);}", "E_MOVE");
    reject_code(
        "fn main(){let text=\"hello\";if true {print(move text);}}",
        "E_MOVE",
    );
    reject_code(
        "import std::collections as c;fn main(){let text=\"hello\";for item in c::range(1){print(move text);}}",
        "E_MOVE",
    );
    reject_code("fn main(){print(move (\"hello\"));}", "E_MOVE");
}

#[test]
fn move_bytecode_rejects_truncation_and_forged_legacy_versions() {
    let program = parse_source("fn main(){let text=\"hello\";print(move text);}").unwrap();
    let executable = engine::validate(&program)
        .unwrap()
        .mir()
        .unwrap()
        .compile(true)
        .unwrap();
    let bytes = executable.encode().unwrap();
    assert_eq!(&bytes[..6], b"MNBC\x06\x00");
    for length in 0..bytes.len() {
        assert!(
            Executable::decode(&bytes[..length]).is_err(),
            "truncated move bytecode must fail at length={length}"
        );
    }
    let mut forged = bytes.clone();
    forged[4] = 5;
    assert!(Executable::decode(&forged).is_err());
    forged[4] = 1;
    assert!(Executable::decode(&forged).is_err());
}
