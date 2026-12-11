use mn_core::{
    engine::{machine::Executable, validate},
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
    let checked = validate(&program).unwrap();
    assert_eq!(checked.run().unwrap(), expected);
    let mir = checked.mir().unwrap();
    for optimize in [false, true] {
        let executable = mir.compile(optimize).unwrap();
        assert_eq!(executable.run().unwrap(), expected, "optimize={optimize}");
        let encoded = executable.encode().unwrap();
        let loaded = Executable::decode(&encoded).unwrap();
        assert_eq!(
            loaded.run().unwrap(),
            expected,
            "round trip optimize={optimize}"
        );
    }
}

#[test]
fn if_else_and_equality_are_bilingual_and_mixed() {
    parity(
        "fn main(){if 2 == 2 {print(\"yes\");} else {print(\"no\");} if false {print(\"bad\");} else {print(\"ok\");}}",
        "yes\nok\n",
    );
    parity(
        "функц main(){хэрэв 2 == 3 {хэвлэх(\"муу\");} үгүйбол {хэвлэх(\"зөв\");} if үнэн {print(\"mixed\");}}",
        "зөв\nmixed\n",
    );
}

#[test]
fn for_break_continue_and_nested_loops_match() {
    parity(
        "import std::collections as c; fn main(){for x in c::vector([1,2,3]) {if x == 2 {continue;} print(x); if x == 3 {break;}}}",
        "1\n3\n",
    );
    parity(
        "import std::collections as c; fn main(){for outer in c::vector([1,2]) {for inner in c::vector([10,20]) {if inner == 10 {continue;} print(outer+inner);}}}",
        "21\n22\n",
    );
}

#[test]
fn empty_for_and_loop_scope_are_safe() {
    parity(
        "import std::collections as c; fn main(){for x in c::range(0) {print(x);} print(7);}",
        "7\n",
    );
    let error = parse_source(
        "import std::collections as c; fn main(){for x in c::vector([1]) {let hidden=x;} print(hidden);}"
    )
    .unwrap_err();
    assert_eq!(error.code, "E_NAME");
}

#[test]
fn scalar_equality_supports_all_c02_scalar_types() {
    parity(
        "fn main(){print(true == true);print(0.0 == -0.0);print(\"a\" == \"a\");}",
        "true\ntrue\ntrue\n",
    );
    assert!(validate(&parse_source("fn main(){print(1 == true);}").unwrap()).is_err());
    assert!(validate(&parse_source("fn main(){print([[1.0]] == [[1.0]]);}").unwrap()).is_err());
}

#[test]
fn recursion_and_return_paths_remain_checked() {
    parity(
        "fn count(n:i64)->i64{if n == 0 {return 0;} else {return count(n-1);}} fn main(){print(count(3));}",
        "0\n",
    );
    assert!(
        validate(&parse_source("fn bad(x:bool)->i64{if x {return 1;}} fn main(){}").unwrap())
            .is_err()
    );
    assert!(
        validate(&parse_source("fn bad()->i64{return 1;print(2);} fn main(){}").unwrap()).is_err()
    );
}

#[test]
fn branch_locals_shadow_safely_and_do_not_escape() {
    parity(
        "fn main(){let x=1;if true {let x=2;print(x);} else {let x=3;print(x);} print(x);}",
        "2\n1\n",
    );
    parity(
        "fn main(){if true {let a=1;} else {let b=2;} let c=3;print(c);}",
        "3\n",
    );
    let error = parse_source("fn main(){if true {let hidden=1;} print(hidden);}")
        .and_then(|program| validate(&program).map(|_| ()))
        .unwrap_err();
    assert_eq!(error.code, "E_NAME");
}

#[test]
fn nested_loop_controls_target_nearest_loop() {
    parity(
        "import std::collections as c; fn main(){for outer in c::vector([1,2]) {for inner in c::vector([1,2]) {if inner == 1 {break;} print(outer); } print(outer+10);}}",
        "11\n12\n",
    );
    parity(
        "import std::collections as c; fn main(){for x in c::vector([1,2,3]) {if x == 2 {break;} print(x);} print(9);}",
        "1\n9\n",
    );
}
