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

fn reject(source: &str, code: &str) {
    let error = parse_source(source)
        .and_then(|program| engine::check(&program))
        .unwrap_err();
    assert_eq!(error.code, code, "unexpected diagnostic: {error:?}");
}

#[test]
fn two_parameter_generic_functions_infer_independently() {
    parity(
        "fn choose<A,B>(first:A,second:B)->A{return first;}fn main(){print(choose(21,\"unused\"));}",
        "21\n",
    );
    parity(
        "функц сонго<А,Б>(эхний:А,хоёрдох:Б)->А{буцаах эхний;}функц main(){хэвлэх(сонго(21,\"хэрэггүй\"));}",
        "21\n",
    );
}

#[test]
fn explicit_generic_arguments_select_both_specializations() {
    parity(
        "fn choose<A,B>(first:A,second:B)->A{return first;}fn main(){print(choose<i64,string>(21,\"unused\"));}",
        "21\n",
    );
    parity(
        "fn choose<A,B>(first:A,second:B)->B{return second;}fn main(){print(choose<string,bool>(\"unused\",true));}",
        "true\n",
    );
}

#[test]
fn every_scalar_pair_has_a_deterministic_specialization() {
    for (first, second, value, other, expected) in [
        ("i64", "i64", "1", "0", "1\n"),
        ("i64", "f64", "1", "0.0", "1\n"),
        ("i64", "bool", "1", "true", "1\n"),
        ("i64", "string", "1", "\"x\"", "1\n"),
        ("f64", "i64", "1.5", "0", "1.5\n"),
        ("f64", "f64", "1.5", "0.0", "1.5\n"),
        ("f64", "bool", "1.5", "true", "1.5\n"),
        ("f64", "string", "1.5", "\"x\"", "1.5\n"),
        ("bool", "i64", "true", "0", "true\n"),
        ("bool", "f64", "true", "0.0", "true\n"),
        ("bool", "bool", "true", "false", "true\n"),
        ("bool", "string", "true", "\"x\"", "true\n"),
        ("string", "i64", "\"x\"", "0", "x\n"),
        ("string", "f64", "\"x\"", "0.0", "x\n"),
        ("string", "bool", "\"x\"", "true", "x\n"),
        ("string", "string", "\"x\"", "\"y\"", "x\n"),
    ] {
        let source = format!(
            "fn choose<A,B>(first:A,second:B)->A{{return first;}}fn main(){{print(choose<{first},{second}>({value},{other}));}}"
        );
        parity(&source, expected);
    }
}

#[test]
fn generic_declarations_and_calls_have_bounded_diagnostics() {
    reject(
        "fn choose<A,B>(first:A,second:B)->A{return first;}fn main(){print(choose<i64>(1,\"x\"));}",
        "E_ARGUMENTS",
    );
    reject(
        "fn choose<A,B>(first:A,second:B)->A{return first;}fn main(){print(choose<i64,f64>(1,true));}",
        "E_ARGUMENTS",
    );
    reject(
        "fn duplicate<A,A>(first:A,second:A)->A{return first;}fn main(){}",
        "E_DUPLICATE",
    );
    reject(
        "fn too_many<A,B,C>(first:A,second:B)->A{return first;}fn main(){}",
        "E_LIMIT",
    );
    reject(
        "fn bad<A,B>(first:A,second:B)->A{return second;}fn main(){print(bad(1,true));}",
        "E_TYPE",
    );
}

#[test]
fn existing_unary_trait_bounds_remain_compatible() {
    parity(
        "trait Double{fn apply(x:Self)->Self;}impl Double for i64{fn apply(x:i64)->i64{return x+x;}}fn twice<T:Double>(x:T)->T{return Double::apply(x);}fn main(){print(twice(21));}",
        "42\n",
    );
    reject(
        "trait Double{fn apply(x:Self)->Self;}impl Double for i64{fn apply(x:i64)->i64{return x+x;}}fn twice<T:Double>(x:T)->T{return Double::apply(x);}fn main(){print(twice(2.0));}",
        "E_ARGUMENTS",
    );
    parity(
        "trait Double{fn apply(x:Self)->Self;}impl Double for i64{fn apply(x:i64)->i64{return x+x;}}fn twice<A:Double,B>(first:A,second:B)->A{return Double::apply(first);}fn main(){print(twice(21,true));}",
        "42\n",
    );
}

#[test]
fn malformed_generic_calls_and_bounds_fail_without_panics() {
    reject(
        "fn choose<A,B>(first:A,second:B)->A{return first;}fn main(){print(choose<i64,string>(1,true));}",
        "E_ARGUMENTS",
    );
    reject(
        "fn choose<A,B>(first:A,second:B)->A{return first;}fn main(){print(choose<i64,string,bool>(1,\"x\",true));}",
        "E_ARGUMENTS",
    );
    reject(
        "fn choose<A,B>(first:A,second:B)->A{return first;}fn main(){print(choose<,>(1,\"x\"));}",
        "E_TYPE",
    );
    reject(
        "fn choose<A:Missing,B>(first:A,second:B)->A{return first;}fn main(){print(choose(1,\"x\"));}",
        "E_TRAIT",
    );
}
