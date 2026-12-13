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
        let encoded = executable.encode().unwrap();
        assert_eq!(
            Executable::decode(&encoded).unwrap().run().unwrap(),
            expected,
            "mnbc round trip optimize={optimize}: {source}"
        );
    }
}

fn reject_with(source: &str, code: &str) {
    let err = parse_source(source)
        .and_then(|p| engine::check(&p))
        .expect_err("must reject");
    assert_eq!(err.code, code, "diagnostic for {source}: {err:?}");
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
fn all_numeric_types_accept_literals() {
    parity(
        "fn main(){let a:i8=-128;let b:i16=32767;let c:i32=-100;let d:i64=42;let e:u8=255;let f:u16=65535;let g:u32=7;let h:u64=9;print(a);print(b);print(c);print(d);print(e);print(f);print(g);print(h);}",
        "-128\n32767\n-100\n42\n255\n65535\n7\n9\n",
    );
    parity(
        "fn main(){let a:f16=1.5;let b:f32=2.25;let c:f64=0.5;let d:bf16=2.5;print(a);print(b);print(c);print(d);}",
        "1.5\n2.25\n0.5\n2.5\n",
    );
}

#[test]
fn mongolian_aliases_match_english() {
    parity(
        "функц main(){хувьсагч а:бүхэл8у=200;хувьсагч б:бүхэл32=-100;хувьсагч в:бодит32=1.5;хувьсагч г:бф16=2.5;хэвлэх(а);хэвлэх(б);хэвлэх(в);хэвлэх(г);}",
        "200\n-100\n1.5\n2.5\n",
    );
    parity(
        "функц main(){хувьсагч а:бүхэл8=-128;хувьсагч б:бүхэл16у=65535;хувьсагч в:бодит16=0.5;хэвлэх(а);хэвлэх(б);хэвлэх(в);}",
        "-128\n65535\n0.5\n",
    );
}

#[test]
fn literal_range_is_checked_statically() {
    reject_with("fn main(){let a:u8=300;}", "E_CAST_RANGE");
    reject_with("fn main(){let a:u8=-1;}", "E_CAST_RANGE");
    reject_with("fn main(){let a:i8=128;}", "E_CAST_RANGE");
    reject_with("fn main(){let a:i16=-32769;}", "E_CAST_RANGE");
    reject_with("fn main(){let a:u16=70000;}", "E_CAST_RANGE");
}

#[test]
fn unsigned_arithmetic_overflows_at_runtime_both_backends() {
    runtime_reject(
        "fn main(){let a:u8=200;let b:u8=a+a;print(b);}",
        "E_OVERFLOW",
    );
    runtime_reject("fn main(){let a:u8=1;let b:u8=0;print(a/b);}", "E_DIV_ZERO");
}

#[test]
fn narrow_signed_bindings_range_check_both_backends() {
    runtime_reject(
        "fn main(){let a:i32=2000000000;let b:i32=a+a;print(b);}",
        "E_OVERFLOW",
    );
    runtime_reject(
        "fn main(){let a:i8=100;let b:i8=a+a;print(b);}",
        "E_OVERFLOW",
    );
    parity(
        "fn main(){let a:i32=1000000000;let b:i32=a+a;print(b);}",
        "2000000000\n",
    );
}

#[test]
fn explicit_casts_convert_and_range_check() {
    parity(
        "fn main(){let a:i64=255;let b:u8=u8(a);print(b);let c:i32=i32(a);print(c);}",
        "255\n255\n",
    );
    runtime_reject(
        "fn main(){let a:i64=300;let b:u8=u8(a);print(b);}",
        "E_CAST",
    );
}

#[test]
fn float_widening_and_mixed_casts() {
    parity(
        "fn main(){let a:f32=1.5;let b:f64=f64(a);print(b);let c:f16=0.5;let d:f32=f32(c);print(d);}",
        "1.5\n0.5\n",
    );
}

#[test]
fn same_type_arithmetic_stays_in_type() {
    parity(
        "fn main(){let a:u16=60000;let five:u16=5000;let b:u16=a+five;print(b);let c:f32=1.25;let two:f32=2.0;let d:f32=c*two;print(d);}",
        "65000\n2.5\n",
    );
}

#[test]
fn extended_numerics_require_mnbc7() {
    let p = parse_source("fn main(){let a:u8=200;print(a);}").unwrap();
    let checked = engine::validate(&p).unwrap();
    let enc = checked
        .mir()
        .unwrap()
        .compile(false)
        .unwrap()
        .encode()
        .unwrap();
    assert_eq!(&enc[..6], b"MNBC\x07\x00");
    let p = parse_source("fn main(){let a:i64=1;print(a);}").unwrap();
    let checked = engine::validate(&p).unwrap();
    let enc = checked
        .mir()
        .unwrap()
        .compile(false)
        .unwrap()
        .encode()
        .unwrap();
    assert!(enc[4] < 7, "plain i64 module must not require MNBC7");
}

#[test]
fn mismatched_operand_types_rejected() {
    reject_with("fn main(){let a:u8=1;let b:i16=2;print(a+b);}", "E_TYPE");
    reject_with("fn main(){let a:u8=1.5;}", "E_TYPE");
    reject_with("fn main(){let a:u8=1;print(-a);}", "E_TYPE");
}

#[test]
fn narrow_signed_negation_and_division_overflow_both_backends() {
    runtime_reject("fn main(){let a:i8=-128;print(-a);}", "E_OVERFLOW");
    runtime_reject(
        "fn main(){let a:i8=-128;let c:i8=-1;let b=a/c;print(b);}",
        "E_OVERFLOW",
    );
    runtime_reject("fn main(){let a:i32=-2147483648;print(-a);}", "E_OVERFLOW");
}

#[test]
fn nonliteral_narrowing_rejected_statically() {
    reject_with("fn main(){let a:i64=300;let b:u8=a;print(b);}", "E_TYPE");
    reject_with("fn main(){let a:f64=1.5;let b:f32=a;print(b);}", "E_TYPE");
    runtime_reject(
        "fn f(x:i64)->u8{return u8(x);} fn main(){let a:i64=300;let b:u8=f(a);print(b);}",
        "E_CAST",
    );
}

#[test]
fn extended_equality_both_backends() {
    parity("fn main(){let a:u8=1;let b:u8=1;print(a==b);}", "true\n");
    parity("fn main(){let a:i8=-5;let b:i8=-5;print(a==b);}", "true\n");
    parity(
        "fn main(){let a:f32=1.5;let b:f32=1.5;print(a==b);}",
        "true\n",
    );
}

#[test]
fn cast_matrix_covers_numeric_pairs() {
    parity(
        "fn main(){let a:u8=200;let b:f64=f64(a);print(b);let c:i64=42;let d:f16=f16(c);print(d);let e:f32=42.0;let f:i64=i64(e);print(f);}",
        "200.0\n42.0\n42\n",
    );
    runtime_reject(
        "fn main(){let x:i64=9223372036854775807;let a:u64=u64(x);let m:u64=a+a;let c:u64=m+u64(1);let b:i64=i64(c);print(b);}",
        "E_CAST",
    );
}

#[test]
fn mnbc_version_never_downgrades() {
    let p = parse_source(
        "fn a(x:u8)->u8{return x;} fn b()->Array<i64,2>{return [1,2];} fn main(){print(b());}",
    )
    .unwrap();
    let checked = engine::validate(&p).unwrap();
    let enc = checked
        .mir()
        .unwrap()
        .compile(false)
        .unwrap()
        .encode()
        .unwrap();
    assert_eq!(&enc[..6], b"MNBC\x07\x00");
    assert_eq!(Executable::decode(&enc).unwrap().run().unwrap(), "[1, 2]\n");
}

#[test]
fn f16_bf16_nan_not_equal_to_itself() {
    // NaN literals are rejected statically, so use inf-inf via f64? f16 inf via large literal cast path is allowed; inf/inf = NaN.
    parity(
        "fn main(){let a:f64=1.0;let z:f64=0.0;let n:f64=a/z;let h:f16=f16(n);let nan:f16=h/h;print(nan==nan);}",
        "false\n",
    );
}
