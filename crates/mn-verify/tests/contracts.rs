use mn_core::frontend::parse;
use mn_verify::verify_program;

#[test]
fn proves_safe_division_and_ensures_en_and_mn() {
    let en = r#"
fn safe_div(a: i64, b: i64) -> i64
    requires a >= 0, a <= 1000, b >= 1, b <= 100
    ensures result >= 0, result <= 1000
{
    return a / b;
}
fn main() {
    print(safe_div(20, 4));
}
"#;
    let mn = r#"
функц safe_div(a: бүхэл64, b: бүхэл64) -> бүхэл64
    шаардана a >= 0, a <= 1000, b >= 1, b <= 100
    батална result >= 0, result <= 1000
{
    буцаах a / b;
}
функц main() {
    хэвлэх(safe_div(20, 4));
}
"#;
    for src in [en, mn] {
        let prog = parse(src).expect("parse");
        let rep = verify_program(&prog);
        assert!(rep.is_ok(), "unexpected violations: {:?}", rep.violations);
        assert_eq!(rep.contracts_checked, 6);
    }
}

#[test]
fn detects_div_zero_overflow_ensures_and_callsite_requires() {
    let div_zero = r#"
fn bad_div(a: i64, b: i64) -> i64
    requires a >= 0
{
    return a / b;
}
fn main() { print(bad_div(10, 2)); }
"#;
    let rep = verify_program(&parse(div_zero).unwrap());
    assert!(rep
        .violations
        .iter()
        .any(|v| v.code == "E_CONTRACT_DIV_ZERO"));

    let overflow = r#"
fn bad_add(a: i64, b: i64) -> i64
    requires a >= 0
{
    return a + b;
}
fn main() { print(bad_add(1, 2)); }
"#;
    let rep = verify_program(&parse(overflow).unwrap());
    assert!(rep
        .violations
        .iter()
        .any(|v| v.code == "E_CONTRACT_OVERFLOW"));

    let bad_ensures = r#"
fn bad_post(x: i64) -> i64
    requires x >= 0, x <= 10
    ensures result >= 5
{
    return x;
}
fn main() { print(bad_post(3)); }
"#;
    let rep = verify_program(&parse(bad_ensures).unwrap());
    assert!(rep
        .violations
        .iter()
        .any(|v| v.code == "E_CONTRACT_ENSURES"));

    let bad_call = r#"
fn need_pos(x: i64) -> i64
    requires x >= 1, x <= 100
{
    return x;
}
fn main() {
    print(need_pos(0));
}
"#;
    let rep = verify_program(&parse(bad_call).unwrap());
    assert!(rep
        .violations
        .iter()
        .any(|v| v.code == "E_CONTRACT_REQUIRES"));
}

#[test]
fn eliminates_proven_array_bounds_checks() {
    let src = r#"
import std::collections;
fn sum_first_three() -> i64 {
    let arr: Array<i64, 4> = [10, 20, 30, 40];
    let mut acc = 0;
    for i in collections::range(4) {
        let _x = collections::get(arr, i);
        acc = acc + i;
    }
    let _y = collections::get(arr, 2);
    return acc;
}
fn main() {
    print(sum_first_three());
}
"#;
    let mut sources = mn_core::frontend::project::Sources::default();
    let prog = sources
        .parse(src.into(), |m| Err(format!("missing {m}")))
        .expect("parse");
    let rep = verify_program(&prog);
    assert!(rep.is_ok(), "violations: {:?}", rep.violations);
    assert!(
        rep.eliminated_bounds_checks >= 2,
        "expected >= 2 eliminated bounds checks, got {}",
        rep.eliminated_bounds_checks
    );
}
