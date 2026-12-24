use mn_core::{
    engine::{self, BootstrapBudget},
    frontend::project::Sources,
};
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_selfhost_test(driver: &str) -> mn_core::frontend::Program {
    let src_dir = repo_root().join("selfhost/src");
    let mut sources = Sources::default();
    sources
        .parse(driver.to_owned(), |module| {
            let path = src_dir.join(format!("{}.mn", module.replace("::", "/")));
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
        })
        .unwrap()
}

#[test]
fn selfhost_frontend_unicode_bilingual_and_diagnostics() {
    let driver = r#"
import arena as a;
import unicode as u;
import lexer as lx;
import parser as p;
import sema as sm;
import std::collections as c;
import std::string as s;

fn chk(code: string) -> i64 {
    let ast = p::parse_source_only(a::str_to_bytes(code));
    if p::ast_is_err(ast) {
        return 0 - a::gi(ast, 0);
    }
    let res = sm::check_program(ast);
    return a::gi(res, 0);
}

fn main() {
    // 1. Bilingual Mongolian Cyrillic program passes lex/parse/sema.
    print(chk("функц нэмэх(а: бүхэл64, б: бүхэл64) -> бүхэл64 { буцаах а + б; } функц main() { хувьсагч өөрийн = 1; хэрэв үнэн { хэвлэх(нэмэх(өөрийн, 2)); } үгүйбол { хэвлэх(0); } }"));
    // 2. NFC normalization: cafe + combining acute == café.
    let mut nfc_src = a::str_to_bytes("fn main() { let cafe");
    nfc_src = c::push(nfc_src, 204);
    nfc_src = c::push(nfc_src, 129);
    nfc_src = a::bytes_push_str(nfc_src, " = 1; print(1); }");
    let lx_nfc = lx::lex_source(nfc_src);
    print(lx::tok_err(lx_nfc));
    // 3. Mixed script rejected (E_SCRIPT -> 12).
    let mut mix = a::str_to_bytes("fn main() { let a");
    mix = c::push(mix, 208);
    mix = c::push(mix, 144);
    mix = a::bytes_push_str(mix, " = 1; }");
    print(lx::tok_err(lx::lex_source(mix)));
    // 4. Confusable homoglyph rejected (E_CONFUSABLE -> 3).
    let mut conf = a::str_to_bytes("fn main() { let A = 1; let ");
    conf = c::push(conf, 208);
    conf = c::push(conf, 144);
    conf = a::bytes_push_str(conf, " = 2; }");
    print(lx::tok_err(lx::lex_source(conf)));
    // 5. Tensor shape mismatch rejected (E_SHAPE -> 7).
    print(chk("fn main() { let A = [[1.0, 2.0, 3.0]]; let B = [[1.0], [2.0]]; print(A @ B); }"));
    // 6. Immutable assignment rejected (E_IMMUTABLE -> 5).
    print(chk("fn main() { let x = 1; x = 2; }"));
    // 7. Use after move rejected (E_MOVE -> 6).
    print(chk("fn main() { let x = \"hi\"; let y = move x; print(x); }"));
    // 8. Non-exhaustive match rejected (E_EXHAUSTIVE -> 8).
    print(chk("enum S<T> { L(T), R(T) } fn main() { let s = S::L(1); print(match s { L(n) => n }); }"));
    // 9. Same-block duplicate let rejected (E_DUPLICATE -> 4).
    print(chk("fn main() { let x = 1; let x = 2; print(x); }"));
    // 10. Sibling-block shadowing with different types allowed (0).
    print(chk("fn main() { if true { let x = 1; print(x); } else { let x = \"ok\"; print(x); } }"));
    // 10b. Let annotation mismatch rejected (E_TYPE -> 2).
    print(chk("fn main() { let x: i64 = \"bad\"; print(x); }"));
    // 11. Parse selfhost/src/sema.mn + transitive imports -> E_MAIN (12) proves clean parse/cycle/pass1.
    let sema_proj = p::parse_project(a::str_to_bytes("selfhost/src/sema.mn"));
    print(a::gi(sema_proj, 1));
    print(a::gi(sm::check_program(sema_proj), 0));
}
"#;
    let prog = load_selfhost_test(driver);
    let out = engine::run_bootstrap(&prog, &repo_root(), &[], BootstrapBudget::default()).unwrap();
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(
        lines,
        vec![
            "0",  // bilingual MN program OK
            "0",  // NFC OK
            "2",  // E_SCRIPT
            "3",  // E_CONFUSABLE
            "7",  // E_SHAPE
            "5",  // E_IMMUTABLE
            "6",  // E_MOVE
            "8",  // E_EXHAUSTIVE
            "4",  // E_DUPLICATE
            "0",  // sibling blocks shadowing OK
            "2",  // E_TYPE on let annotation mismatch
            "2",  // sema.mn + arena.mn (2 modules loaded)
            "12", // E_MAIN (no main() in sema.mn)
        ]
    );
}

#[test]
fn selfhost_frontend_detects_module_cycle() {
    let tmp = std::env::temp_dir().join(format!("mn-cycle-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(
        tmp.join("entry.mn"),
        "import a as a;\nfn main() { print(a::f()); }\n",
    )
    .unwrap();
    std::fs::write(
        tmp.join("a.mn"),
        "module a;\nimport b as b;\npub fn f() -> i64 { return b::g(); }\n",
    )
    .unwrap();
    std::fs::write(
        tmp.join("b.mn"),
        "module b;\nimport a as a;\npub fn g() -> i64 { return a::f(); }\n",
    )
    .unwrap();

    let driver = r#"
import arena as a;
import parser as p;
import sema as sm;
fn main() {
    let proj = p::parse_project(a::str_to_bytes("entry.mn"));
    print(a::gi(sm::check_program(proj), 0));
}
"#;
    let prog = load_selfhost_test(driver);
    let out = engine::run_bootstrap(&prog, &tmp, &[], BootstrapBudget::default()).unwrap();
    assert_eq!(out, "13\n"); // E_MODULE_CYCLE
    let _ = std::fs::remove_dir_all(&tmp);
    let _ = Path::new("");
}
