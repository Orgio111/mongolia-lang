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
            &encoded[..6],
            b"MNBC\x05\x00",
            "multi-field records require MNBC 5"
        );
        let loaded = Executable::decode(&encoded).unwrap();
        assert_eq!(
            loaded.run().unwrap(),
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
fn multi_field_records_match_reference_and_mnvm() {
    parity(
        "struct Point<T>{x:T,y:T}fn main(){let p:Point<i64>=Point::new(3,4);print(p.x);print(p.y);}",
        "3\n4\n",
    );
    parity(
        "бүтэц Цэг<Т>{нэг:Т,хоёр:Т}функц main(){хувьсагч цэг:Цэг<бүхэл64>=Цэг::new(3,4);хэвлэх(цэг.нэг);хэвлэх(цэг.хоёр);}",
        "3\n4\n",
    );
}

#[test]
fn multi_field_records_support_scalar_specializations() {
    parity(
        "struct Pair<T>{first:T,second:T}fn main(){let p=Pair::new(\"left\",\"right\");print(p.first);print(p.second);}",
        "left\nright\n",
    );
}

#[test]
fn multi_field_record_diagnostics_are_bounded() {
    reject("struct Empty<T>{}fn main(){}", "E_PARSE");
    reject("struct Duplicate<T>{x:T,x:T}fn main(){}", "E_DUPLICATE");
    reject(
        "struct Point<T>{x:T,y:T}fn main(){let p=Point::new(1,2);print(p.z);}",
        "E_TYPE",
    );
    reject(
        "struct Point<T>{x:T,y:T}fn main(){let p=Point::new(1);}",
        "E_ARGUMENTS",
    );
    reject(
        "struct Point<T>{x:T,y:T}fn main(){let p=Point::new(1,true);}",
        "E_ARGUMENTS",
    );
    reject(
        "struct A<T>{x:T,y:T}struct B<T>{x:T,y:T}fn main(){let p:B<i64>=A::new(1,2);}",
        "E_TYPE",
    );
    reject(
        "enum Side<T>{Left(T),Right(T)}fn main(){let s=Side::Left(1);print(s.x);}",
        "E_TYPE",
    );

    let fields = (0..17)
        .map(|index| format!("fld{index}:T"))
        .collect::<Vec<_>>()
        .join(",");
    reject(
        &format!("struct Wide<T>{{{fields}}}fn main(){{}}"),
        "E_LIMIT",
    );
}

#[test]
fn multi_field_signature_requires_mnbc_v5_without_data_opcode() {
    let program = parse_source(
        "struct Point<T>{x:T,y:T}fn identity(p:Point<i64>)->Point<i64>{return p;}fn main(){}",
    )
    .unwrap();
    let executable = engine::validate(&program)
        .unwrap()
        .mir()
        .unwrap()
        .compile(true)
        .unwrap();
    let bytes = executable.encode().unwrap();
    assert_eq!(&bytes[..6], b"MNBC\x05\x00");
    assert_eq!(Executable::decode(&bytes).unwrap().encode().unwrap(), bytes);
}

#[test]
fn multi_field_bytecode_rejects_truncation() {
    let program =
        parse_source("struct Point<T>{x:T,y:T}fn main(){let p=Point::new(3,4);print(p.x);}")
            .unwrap();
    let executable = engine::validate(&program)
        .unwrap()
        .mir()
        .unwrap()
        .compile(true)
        .unwrap();
    let bytes = executable.encode().unwrap();
    assert_eq!(&bytes[..6], b"MNBC\x05\x00");
    for length in 0..bytes.len() {
        assert!(
            Executable::decode(&bytes[..length]).is_err(),
            "length={length}"
        );
    }
}
