//! Phase 4 tests: 8-file adversarial Unicode corpus (D01), bounded lexer/parser (D02),
//! type/shape safety (D03), 5 active IR/MIR/SSA/TensorIR/Bytecode verifiers (D04),
//! and pass differential (`opt == no-opt`) tests.

use mn_core::{
    engine::{
        machine::Executable,
        validate,
        verifiers::{verify_cfg_dominance, verify_tensor_type},
        verify_all_passes, verify_bytecode, verify_mir,
    },
    frontend::{self, lex_bytes, Type},
    shape,
};
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn unicode_8_file_adversarial_corpus() {
    let dir = repo_root().join("tests/unicode");

    // 1. NFC identifier -> PASS & runs cleanly
    let nfc = std::fs::read(dir.join("nfc_identifier.mn")).unwrap();
    let nfc_src = std::str::from_utf8(&nfc).unwrap();
    let p_nfc = frontend::parse(nfc_src).unwrap();
    assert_eq!(validate(&p_nfc).unwrap().run().unwrap(), "42\n");

    // 2. NFD identifier -> normalizes to NFC, matches NFC reference, runs cleanly
    let nfd = std::fs::read(dir.join("nfd_identifier.mn")).unwrap();
    let nfd_src = std::str::from_utf8(&nfd).unwrap();
    let p_nfd = frontend::parse(nfd_src).unwrap();
    assert_eq!(validate(&p_nfd).unwrap().run().unwrap(), "7\n");

    // 3. Mixed Latin/Cyrillic script -> E_SCRIPT
    let mixed = std::fs::read(dir.join("mixed_script.mn")).unwrap();
    assert_eq!(lex_bytes(&mixed).unwrap_err().code, "E_SCRIPT");

    // 4. Confusable Latin/Cyrillic -> E_CONFUSABLE
    let conf = std::fs::read(dir.join("confusable_identifier.mn")).unwrap();
    assert_eq!(lex_bytes(&conf).unwrap_err().code, "E_CONFUSABLE");

    // 5. Bidi control (Trojan Source RLO U+202E) -> E_BIDI
    let bidi = std::fs::read(dir.join("bidi_control.mn")).unwrap();
    assert_eq!(lex_bytes(&bidi).unwrap_err().code, "E_BIDI");

    // 6. Zero-width spoofing char (ZWSP U+200B) -> E_ZERO_WIDTH
    let zw = std::fs::read(dir.join("zero_width.mn")).unwrap();
    assert_eq!(lex_bytes(&zw).unwrap_err().code, "E_ZERO_WIDTH");

    // 7. Excessive combining marks -> E_UNICODE_LIMIT
    let comb = std::fs::read(dir.join("combining_stress.mn")).unwrap();
    assert_eq!(lex_bytes(&comb).unwrap_err().code, "E_UNICODE_LIMIT");

    // 8. Invalid UTF-8 encoding -> E_UTF8
    let inv = std::fs::read(dir.join("invalid_encoding.mn")).unwrap();
    assert_eq!(lex_bytes(&inv).unwrap_err().code, "E_UTF8");
}

#[test]
fn bounded_lexer_and_parser_stress() {
    // Source exceeding 1 MiB rejected.
    let huge = vec![b' '; (1024 * 1024) + 16];
    assert_eq!(lex_bytes(&huge).unwrap_err().code, "E_LIMIT");

    // Identifier > 256 bytes rejected.
    let long_id = format!("fn main() {{ let {} = 1; }}", "a".repeat(300));
    assert_eq!(frontend::lex(&long_id).unwrap_err().code, "E_LIMIT");

    // Excessive nesting depth rejected cleanly (no stack overflow).
    let deep = format!(
        "fn main() {{ let x = {}1{}; }}",
        "(".repeat(200),
        ")".repeat(200)
    );
    assert!(frontend::parse(&deep).is_err());

    // Unterminated string and block comment rejected cleanly.
    assert_eq!(
        frontend::lex("fn main() { let s = \"abc; }")
            .unwrap_err()
            .code,
        "E_STRING"
    );
    assert_eq!(
        frontend::lex("fn main() { /* unclosed ").unwrap_err().code,
        "E_LEX"
    );

    // Integer literal overflow handled cleanly (never panics).
    let huge_hex = "fn main() { let x = 0xffffffffffffffffffffffff; }";
    assert_eq!(frontend::lex(huge_hex).unwrap_err().code, "E_NUMBER");
    let huge_dec = "fn main() { let x: i64 = 99999999999999999999999999999; }";
    assert!(frontend::parse(huge_dec).is_err());
}

#[test]
fn type_shape_and_all_five_verifiers_enforced() {
    // Zero-sized tensor & overflow shape checks.
    assert!(shape::ShapeIR::static_shape(vec![0, 4]).is_err());
    assert!(shape::broadcast_shapes(&[2, 3], &[2, 4]).is_err());
    assert!(shape::matmul_shapes(&[2, 3], &[4, 5]).is_err());
    assert!(verify_tensor_type(&Type::Tensor(0, 2), 1024).is_err());
    assert!(verify_tensor_type(&Type::Tensor(usize::MAX, 2), 1024).is_err());
    assert!(verify_tensor_type(&Type::Tensor(100, 100), 1024).is_err());

    // Negative CFG/SSA verifier tests.
    let err_empty = verify_cfg_dominance(0, 0, |_| vec![], |_| true, |_| vec![], |_| vec![]);
    assert_eq!(err_empty.unwrap_err().code, "E_VERIFIER_SSA");
    let err_term = verify_cfg_dominance(1, 0, |_| vec![], |_| false, |_| vec![], |_| vec![]);
    assert_eq!(err_term.unwrap_err().code, "E_VERIFIER_SSA");
    let err_oob = verify_cfg_dominance(1, 0, |_| vec![5], |_| true, |_| vec![], |_| vec![]);
    assert_eq!(err_oob.unwrap_err().code, "E_VERIFIER_SSA");
    let err_undef = verify_cfg_dominance(1, 0, |_| vec![], |_| true, |_| vec![], |_| vec![42]);
    assert_eq!(err_undef.unwrap_err().code, "E_VERIFIER_SSA");

    // Full 5-verifier pipeline + pass differential (`opt=false` == `opt=true`).
    let src = r#"
fn compute(x: i64) -> i64 {
    if x > 0 {
        return x * 2 + 1;
    }
    return 0 - x;
}
fn main() {
    print(compute(10));
    print(compute(-4));
    let a = [[1.0, 2.0], [3.0, 4.0]];
    let b = [[2.0, 0.0], [1.0, 2.0]];
    print(a @ b);
}
"#;
    let prog = frontend::parse(src).unwrap();
    let checked = validate(&prog).unwrap();
    let wire = verify_all_passes(&checked).unwrap();
    let mir = checked.mir().unwrap();
    verify_mir(&mir).unwrap();
    let ast_out = checked.run().unwrap();
    let vm_no_opt = mir.compile(false).unwrap().run().unwrap();
    let vm_opt = mir.compile(true).unwrap().run().unwrap();
    let decoded_out = verify_bytecode(&wire).unwrap().run().unwrap();
    assert_eq!(ast_out, vm_no_opt);
    assert_eq!(ast_out, vm_opt);
    assert_eq!(ast_out, decoded_out);

    // Corrupted bytecode fails verifier.
    let mut bad = wire.clone();
    bad[0] = b'X';
    assert!(Executable::decode(&bad).is_err());
}
