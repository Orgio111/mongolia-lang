//! CLI tests for Stage 1 universal ergonomics: mn fmt --to-mn/--to-en/--stdout and --error-format=json.
use std::{
    fs,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

fn temp_file(name: &str, body: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!(
        "mn-univ-{}-{}-{name}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&p, body).unwrap();
    p
}

#[test]
fn fmt_to_mn_and_to_en_roundtrip_via_cli() {
    let src = "fn main() {\n    let x: i64 = 42;\n    print(x);\n}\n";
    let p_en = temp_file("en.mn", src);
    let out_mn = Command::new(env!("CARGO_BIN_EXE_mn"))
        .args(["fmt", p_en.to_str().unwrap(), "--to-mn", "--stdout"])
        .output()
        .unwrap();
    assert!(out_mn.status.success(), "{out_mn:?}");
    let mn_text = String::from_utf8(out_mn.stdout).unwrap();
    assert!(mn_text.contains("функц main") && mn_text.contains("хувьсагч x: бүхэл64"));

    let p_mn = temp_file("mn.mn", &mn_text);
    let out_back = Command::new(env!("CARGO_BIN_EXE_mn"))
        .args(["fmt", p_mn.to_str().unwrap(), "--to-en", "--stdout"])
        .output()
        .unwrap();
    assert!(out_back.status.success(), "{out_back:?}");
    assert_eq!(String::from_utf8(out_back.stdout).unwrap(), src);

    let _ = fs::remove_file(p_en);
    let _ = fs::remove_file(p_mn);
}

#[test]
fn error_format_json_via_cli() {
    let bad = "fn main() {\n    print(does_not_exist);\n}\n";
    let p = temp_file("bad.mn", bad);
    let out = Command::new(env!("CARGO_BIN_EXE_mn"))
        .args([
            "check",
            p.to_str().unwrap(),
            "--error-format=json",
            "--lang",
            "mn",
        ])
        .output()
        .unwrap();
    let _ = fs::remove_file(p);
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.trim().starts_with('{') && stderr.trim().ends_with('}'),
        "{stderr}"
    );
    assert!(stderr.contains("\"code\":\"E_NAME\""), "{stderr}");
    assert!(stderr.contains("\"line\":2"), "{stderr}");
}

#[test]
fn verify_contracts_via_cli() {
    let ok_src = r#"
fn safe_div(a: i64, b: i64) -> i64
    requires a >= 0, a <= 100, b >= 1, b <= 10
    ensures result >= 0
{
    return a / b;
}
fn main() { print(safe_div(20, 4)); }
"#;
    let p_ok = temp_file("ok_contract.mn", ok_src);
    let out_ok = Command::new(env!("CARGO_BIN_EXE_mn"))
        .args(["verify-contracts", p_ok.to_str().unwrap()])
        .output()
        .unwrap();
    let _ = fs::remove_file(p_ok);
    assert!(out_ok.status.success(), "{out_ok:?}");
    let stdout = String::from_utf8(out_ok.stdout).unwrap();
    assert!(stdout.contains("OK: functions=2 contracts=5"), "{stdout}");

    let bad_src = "fn bad(a: i64, b: i64) -> i64 requires a >= 0 { return a / b; } fn main() {}";
    let p_bad = temp_file("bad_contract.mn", bad_src);
    let out_bad = Command::new(env!("CARGO_BIN_EXE_mn"))
        .args([
            "verify-contracts",
            p_bad.to_str().unwrap(),
            "--error-format=json",
        ])
        .output()
        .unwrap();
    let _ = fs::remove_file(p_bad);
    assert_eq!(out_bad.status.code(), Some(1));
    let stderr = String::from_utf8(out_bad.stderr).unwrap();
    assert!(stderr.contains("E_CONTRACT_DIV_ZERO"), "{stderr}");
}
