//! Stage 1 Universal Language conformance tests (dual-script formatter, SOV pipe,
//! exhaustive Option/Result match, BitSlice match_bits, and JSON diagnostics).
use mn_core::{
    diagnostics::render_json,
    engine,
    frontend::{format_source, parse, project::Sources, ScriptTarget},
};

fn run_both(src: &str) -> String {
    let mut sources = Sources::default();
    let prog = sources
        .parse(src.to_owned(), |_| Err("no module".into()))
        .unwrap();
    let checked = engine::validate(&prog).unwrap();
    let interp = checked.run().unwrap();
    let image = checked.mir().unwrap().compile(true).unwrap();
    let vm = image.run().unwrap();
    assert_eq!(interp, vm, "interpreter and VM diverged for:\n{src}");
    // Verify MNBC round-trip encode/decode preserves execution!
    let encoded = image.encode().unwrap();
    let decoded = engine::machine::Executable::decode(&encoded).unwrap();
    let vm_dec = decoded
        .execute(engine::machine::Limits::default())
        .unwrap()
        .0;
    assert_eq!(vm, vm_dec, "MNBC round-trip diverged");
    interp
}

fn check_err_code(src: &str) -> &'static str {
    let mut sources = Sources::default();
    match sources.parse(src.to_owned(), |_| Err("no module".into())) {
        Err(e) => e.code,
        Ok(p) => engine::validate(&p).err().unwrap().code,
    }
}

#[test]
fn dual_script_lossless_format_and_hir_equivalence() {
    let en = r#"// bilingual comment
fn double(x: i64) -> i64 {
    return x * 2;
}
fn main() {
    let a: i64 = 21;
    let b = double(a);
    print(b);
}
"#;
    let mn = format_source(en, ScriptTarget::ToMn).unwrap();
    assert!(mn.contains("функц double"));
    assert!(mn.contains("хувьсагч a: бүхэл64"));
    assert!(mn.contains("буцаах"));
    assert!(mn.contains("хэвлэх"));
    assert!(mn.contains("// bilingual comment"));

    let back_en = format_source(&mn, ScriptTarget::ToEn).unwrap();
    assert_eq!(back_en, en);

    let p_en = parse(en).unwrap();
    let p_mn = parse(&mn).unwrap();
    let c_en = engine::validate(&p_en).unwrap();
    let c_mn = engine::validate(&p_mn).unwrap();
    assert_eq!(c_en.hir_dump(), c_mn.hir_dump());
    assert_eq!(run_both(en), "42\n");
    assert_eq!(run_both(&mn), "42\n");
}

#[test]
fn sov_pipe_operator_en_and_mn() {
    let en = r#"
fn add(a: i64, b: i64) -> i64 { return a + b; }
fn triple(x: i64) -> i64 { return x * 3; }
fn main() {
    5 |> add(2) |> triple() |> print();
    let v = 10 |> add(4) |> triple;
    v |> print;
}
"#;
    let mn = r#"
функц add(a: бүхэл64, b: бүхэл64) -> бүхэл64 { буцаах a + b; }
функц triple(x: бүхэл64) -> бүхэл64 { буцаах x * 3; }
функц main() {
    5 |> add(2) |> triple() |> хэвлэ();
    хувьсагч v = 10 |> add(4) |> triple;
    v |> хэвлэ;
}
"#;
    assert_eq!(run_both(en), "21\n42\n");
    assert_eq!(run_both(mn), "21\n42\n");
}

#[test]
fn exhaustive_option_and_result_match_both_backends() {
    let en = r#"
import std::error;
fn safe_div(a: i64, b: i64) -> Result[i64, i64] {
    let r = error::checked_div(a, b);
    let out = match r {
        Ok(v) => v,
        Err(code) => -code,
    };
    return error::ok(out);
}
fn main() {
    let opt1: Option[i64] = error::some(42);
    let opt2: Option[i64] = error::none();
    let a = match opt1 {
        Some(v) => v + 1,
        None => 0,
    };
    let b = match opt2 {
        Some(v) => v,
        None => 99,
    };
    print(a);
    print(b);
    let r1 = error::checked_div(20, 4);
    let r2 = error::checked_div(20, 0);
    let c = match r1 { Ok(v) => v, Err(e) => -e };
    let d = match r2 { Ok(v) => v, Err(e) => -e };
    print(c);
    print(d);
    let _u = safe_div(10, 2);
}
"#;
    assert_eq!(run_both(en), "43\n99\n5\n-1\n");

    // Mongolian equivalents
    let mn = r#"
импорт std::error гэж err;
функц main() {
    хувьсагч o: Сонголт[бүхэл64] = err::some(7);
    хувьсагч res = тохируулах o {
        Байгаа(v) => v * 6,
        Хоосон => 0,
    };
    хэвлэ(res);
}
"#;
    assert_eq!(run_both(mn), "42\n");

    // Negative: missing None arm -> E_EXHAUSTIVE
    let bad = r#"
import std::error;
fn main() {
    let o: Option[i64] = error::some(1);
    let x = match o { Some(v) => v };
    print(x);
}
"#;
    assert_eq!(check_err_code(bad), "E_EXHAUSTIVE");
}

#[test]
fn bitslice_match_bits_en_mn_and_negative() {
    let en = r#"
import std::collections;
import std::bits;
fn main() {
    let p0 = collections::byte_vec();
    let p1 = collections::push(p0, 0xAB);
    let p2 = collections::push(p1, 0b01011010);
    let p3 = collections::push(p2, 99);
    let pkt: BitSlice = p3;
    let decoded = match_bits pkt {
        <<0xAB:8, hi:4, lo:4, rest:bytes>> => hi * 100 + lo * 10 + collections::len(rest),
        _ => -1,
    };
    print(decoded);
    let miss = match_bits pkt {
        <<0xFF:8, x:8>> => x,
        _ => -42,
    };
    print(miss);
}
"#;
    // hi = 0b0101 = 5, lo = 0b1010 = 10, len(rest) = 1 -> 500 + 100 + 1 = 601
    assert_eq!(run_both(en), "601\n-42\n");

    let mn = r#"
импорт std::collections гэж col;
импорт std::bits гэж b;
функц main() {
    хувьсагч p0 = col::byte_vec();
    хувьсагч p1 = col::push(p0, 0xCD);
    хувьсагч p2 = col::push(p1, 0x34);
    хувьсагч pkt: БитЗүсмэл = p2;
    хувьсагч x = бит_тааруулах pkt {
        <<0xCD:8, a:4, c:4>> => a * 10 + c,
        _ => -1,
    };
    хэвлэх(x);
}
"#;
    assert_eq!(run_both(mn), "34\n");

    // Negative: missing wildcard arm -> E_EXHAUSTIVE
    let bad = r#"
import std::collections;
fn main() {
    let pkt: BitSlice = collections::byte_vec();
    let x = match_bits pkt {
        <<0x01:8>> => 1,
    };
    print(x);
}
"#;
    assert_eq!(check_err_code(bad), "E_EXHAUSTIVE");
}

#[test]
fn json_diagnostic_format_is_structured() {
    let src = "fn main() {\n    print(missing);\n}\n";
    let err = engine::validate(&parse(src).unwrap()).err().unwrap();
    let j = render_json(src, "demo.mn", &err, "mn");
    assert!(j.starts_with('{') && j.ends_with('}'));
    assert!(j.contains("\"code\":\"E_NAME\""));
    assert!(j.contains("\"file\":\"demo.mn\""));
    assert!(j.contains("\"line\":2"));
    assert!(j.contains("\"hint\":"));
}
