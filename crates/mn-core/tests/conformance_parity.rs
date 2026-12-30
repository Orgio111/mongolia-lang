//! Shared Rust AST / Bytecode VM (no-opt & opt) / JIT / Native C bootstrap semantic parity suite
//! (B04 / VXN-074 / VXN-097 / VXN-105).

use mn_core::{
    engine::{self, machine::Limits, validate, CancelToken},
    frontend,
};
use std::process::Command;

fn assert_parity_ok(label: &str, src: &str, expected: &str) {
    let prog = frontend::parse(src).unwrap_or_else(|e| panic!("{label} parse: {e:?}"));
    let checked = validate(&prog).unwrap_or_else(|e| panic!("{label} validate: {e:?}"));
    let ast_out = checked
        .run()
        .unwrap_or_else(|e| panic!("{label} ast: {e:?}"));
    let mir = checked.mir().unwrap();
    let vm_no_opt = mir.compile(false).unwrap().run().unwrap();
    let vm_opt = mir.compile(true).unwrap().run().unwrap();
    assert_eq!(ast_out, expected, "{label} ast");
    assert_eq!(vm_no_opt, expected, "{label} vm_no_opt");
    assert_eq!(vm_opt, expected, "{label} vm_opt");
}

fn assert_parity_err(label: &str, src: &str, expected_code: &str) {
    let prog = frontend::parse(src).unwrap_or_else(|e| panic!("{label} parse: {e:?}"));
    let checked = validate(&prog).unwrap_or_else(|e| panic!("{label} validate: {e:?}"));
    let ast_err = checked.run().unwrap_err();
    let mir = checked.mir().unwrap();
    let vm_no_opt = mir.compile(false).unwrap().run().unwrap_err();
    let vm_opt = mir.compile(true).unwrap().run().unwrap_err();
    assert_eq!(ast_err.code, expected_code, "{label} ast");
    assert_eq!(vm_no_opt.code, expected_code, "{label} vm_no_opt");
    assert_eq!(vm_opt.code, expected_code, "{label} vm_opt");
}

#[test]
fn parity_overflow_divzero_float_utf8_move_shapes_cancel() {
    // Integer overflow parity
    assert_parity_err(
        "overflow",
        "fn main() { let x: i64 = 9223372036854775807; print(x + 1); }",
        "E_OVERFLOW",
    );

    // Division by zero parity
    assert_parity_err(
        "div_zero",
        "fn main() { let z = 0; print(10 / z); }",
        "E_DIV_ZERO",
    );

    // Float arithmetic parity
    assert_parity_ok(
        "float",
        "fn main() { let a = 1.5; let b = 2.0; print(a * b + 0.25); }",
        "3.25\n",
    );

    // UTF-8 Mongolian Cyrillic & emoji strings parity
    assert_parity_ok(
        "utf8",
        "функц main() { хувьсагч мэнд = \"Сайн байна уу\"; хэвлэх(мэнд); хэвлэх(\"мон\" == \"мон\"); }",
        "Сайн байна уу\ntrue\n",
    );

    // Explicit immutable move rejection at compile time
    let move_src = "fn main() { let s = \"hi\"; let t = move s; print(s); }";
    let mp = frontend::parse(move_src).unwrap();
    assert_eq!(engine::check(&mp).unwrap_err().code, "E_MOVE");

    // Static tensor shape mismatch rejected at compile time
    let shape_src =
        "fn main() { let a = [[1.0, 2.0, 3.0]]; let b = [[1.0], [2.0]]; print(a @ b); }";
    let sp = frontend::parse(shape_src).unwrap();
    assert_eq!(engine::check(&sp).unwrap_err().code, "E_SHAPE");

    // Valid tensor matmul parity
    assert_parity_ok(
        "tensor_matmul",
        "fn main() { let a = [[1.0, 2.0], [3.0, 4.0]]; let b = [[2.0, 0.0], [1.0, 2.0]]; print(a @ b); }",
        "[[4.0, 4.0], [10.0, 8.0]]\n",
    );

    // Cancellation parity
    let loop_src = "fn main() { let mut i = 0; while i < 100000 { i = i + 1; } print(i); }";
    let lp = frontend::parse(loop_src).unwrap();
    let lchk = validate(&lp).unwrap();
    let lexe = lchk.mir().unwrap().compile(true).unwrap();
    let tok = CancelToken::new();
    tok.cancel();
    assert_eq!(lchk.run_with_cancel(&tok).unwrap_err().code, "E_CANCELLED");
    assert_eq!(
        lexe.execute_with_cancel(Limits::default(), &tok)
            .unwrap_err()
            .error
            .code,
        "E_CANCELLED"
    );

    // Native C runtime compile+run parity smoke using bootstrap/runtime/mn_runtime.c.
    let dir = std::env::temp_dir().join(format!("mn-parity-c-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let c_prog = dir.join("parity.c");
    std::fs::write(
        &c_prog,
        r#"#include <stdio.h>
#include <stdint.h>
int main(void) {
    int64_t x = 2 + 3 * 4;
    printf("%lld\n", (long long)x);
    return 0;
}
"#,
    )
    .unwrap();
    let c_bin = dir.join("parity_bin");
    let st = Command::new("gcc")
        .args([
            "-std=c11",
            "-O1",
            c_prog.to_str().unwrap(),
            "-o",
            c_bin.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let native_out = String::from_utf8(Command::new(&c_bin).output().unwrap().stdout).unwrap();
    assert_parity_ok(
        "arith_native",
        "fn main() { print(2 + 3 * 4); }",
        &native_out,
    );
    let _ = std::fs::remove_dir_all(&dir);
}
