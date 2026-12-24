use mn_core::{
    engine::{self, BootstrapBudget},
    frontend::project::Sources,
};
use std::{path::PathBuf, process::Command};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_selfhost_test(driver: &str) -> (mn_core::frontend::Program, Sources) {
    let root = repo_root();
    let src_dir = root.join("selfhost/src");
    let mut sources = Sources::default();
    let prog = sources
        .parse(driver.to_owned(), |module| {
            let rel = format!("{}.mn", module.replace("::", "/"));
            let path = if module.starts_with("std::") {
                root.join(&rel)
            } else {
                src_dir.join(&rel)
            };
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
        })
        .unwrap();
    (prog, sources)
}

#[test]
fn selfhost_backend_native_x86_64_obj_aarch64_and_wasm() {
    let driver = r#"
import std::io as io;
import arena as a;
import parser as p;
import sema as sm;
import mir_ssa as mr;
import opt as op;
import codegen_x86_64 as cg64;
import codegen_aarch64 as cgarm;
import codegen_wasm as cgw;

fn compile_x86(src: string, out_path: string) {
    let ast = p::parse_source_only(a::str_to_bytes(src));
    if p::ast_is_err(ast) { print("PARSE_ERR"); print(a::gi(ast, 0)); return; }
    let chk = sm::check_program(ast);
    if a::gi(chk, 0) != 0 { print("SEMA_ERR"); print(a::gi(chk, 0)); return; }
    let mir = op::optimize_mir(mr::lower_program(ast));
    let bin = cg64::emit_x86_64_exec(mir);
    print(io::write_file(out_path, bin));
}

fn main() {
    // 1. Core features: recursion, >6 args (10 params!), for+continue, short-circuit &&/||,
    //    string byte-content equality, Vec/Map/StrMap/Set/Option/Result, COW alias immutability,
    //    f64, tensor @ matmul + transpose + sum, enum match, bilingual MN identifiers.
    compile_x86(
        "import std::collections as c; import std::error as e; import std::string as s; import std::tensor as t; enum Side<T> { L(T), R(T) } fn add10(a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64, a8: i64, a9: i64) -> i64 { return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9; } fn fib(n: i64) -> i64 { if n <= 1 { return n; } return fib(n - 1) + fib(n - 2); } функц main() { хэвлэх(fib(15)); хэвлэх(add10(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)); let z = 0; if z != 0 && (10 / z) > 0 { print(0); } else { print(11); } if z == 0 || (10 / z) > 0 { print(22); } else { print(0); } let a = \"hi\"; let mut b: Vec<u8> = c::byte_vec(); b = c::push(b, 104); b = c::push(b, 105); let c2 = s::from_bytes(b); print(a == c2); print(\"x\" == \"y\"); let v0 = c::vector([10, 20]); let mut v1 = v0; v1 = c::set_at(v1, 0, 99); print(e::unwrap_or(c::get(v0, 0), -1)); print(e::unwrap_or(c::get(v1, 0), -1)); let mut big: Vec<i64> = c::vector([]); let mut i = 0; while i < 50000 { big = c::push(big, i); i = i + 1; } print(c::len(big)); let mut big2: Vec<i64> = c::vector([]); let chunk = c::vector([1, 2, 3, 4, 5]); i = 0; while i < 2000 { big2 = c::append(big2, chunk); i = i + 1; } print(c::len(big2)); let mut m = c::str_map(); m = c::put(m, \"b\", 2); m = c::put(m, \"a\", 1); m = c::put(m, \"c\", 3); print(e::unwrap_or(c::lookup(m, \"a\"), -1)); print(e::unwrap_or(c::lookup(m, \"b\"), -1)); let A = [[1.0, 2.0], [3.0, 4.0]]; let B = [[2.0, 0.0], [1.0, 2.0]]; print(t::sum(A @ B)); print(t::rows(t::transpose(A))); let sv = Side::R(7); print(match sv { L(x) => x, R(y) => y * 3 }); let mut fk = c::vector([1, 2]); i = 0; while i < 100 { let _discard = c::push(fk, 9); fk = c::append(fk, c::vector([3, 4])); i = i + 1; } print(c::len(fk)); }",
        "t_main"
    );

    // 2. Runtime traps: E_DIV_ZERO, E_OVERFLOW, E_INDEX
    compile_x86("fn main() { let z = 0; let y = 1 / z; print(y); }", "t_div0");
    compile_x86("fn main() { let x = 9223372036854775807; let y = x + 1; print(y); }", "t_ovf");
    compile_x86("import std::collections as c; fn main() { let v = c::vector([1]); let w = c::set_at(v, 5, 2); print(w); }", "t_idx");

    // 3. Cross-targets: ELF64 .o, AArch64 ELF64, WASM32
    let tiny = p::parse_source_only(a::str_to_bytes("fn add(a: i64, b: i64) -> i64 { return a + b; } fn main() { print(add(20, 22)); }"));
    let tmir = op::optimize_mir(mr::lower_program(tiny));
    print(io::write_file("t_obj.o", cg64::emit_x86_64_obj(tmir)));
    print(io::write_file("t_arm64", cgarm::emit_aarch64_exec(tmir)));
    print(io::write_file("t_mod.wasm", cgw::emit_wasm(tmir)));
}
"#;

    let tmp = std::env::temp_dir().join(format!("mn-backend-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let (prog, sources) = load_selfhost_test(driver);
    let out =
        engine::run_bootstrap(&prog, &tmp, &[], BootstrapBudget::default()).unwrap_or_else(|e| {
            if let Some((m, src, loc)) = sources.locate(&e) {
                let start = loc.span.start.min(src.len());
                let end = loc.span.end.min(src.len());
                let line = src[..start].bytes().filter(|&b| b == b'\n').count() + 1;
                panic!(
                    "runtime error {} ({}) in {m}:{line}: {:?}",
                    e.code,
                    e.detail,
                    &src[start..end]
                );
            }
            panic!("runtime error: {e:?}");
        });
    assert_eq!(out, "true\ntrue\ntrue\ntrue\ntrue\ntrue\ntrue\n");

    // Execute t_main under completely clean env_clear()!
    let run_main = Command::new(tmp.join("t_main"))
        .env_clear()
        .output()
        .expect("execute native t_main");
    assert!(
        run_main.status.success(),
        "t_main failed: {:?} stderr={}",
        run_main.status,
        String::from_utf8_lossy(&run_main.stderr)
    );
    let stdout = String::from_utf8(run_main.stdout).unwrap();
    assert_eq!(
        stdout,
        "610\n55\n11\n22\ntrue\nfalse\n10\n99\n50000\n10000\n1\n2\n26\n2\n21\n202\n"
    );

    // Check negative traps on native x86-64 binaries.
    for (bin, expected_err) in [
        ("t_div0", "E_DIV_ZERO"),
        ("t_ovf", "E_OVERFLOW"),
        ("t_idx", "E_INDEX"),
    ] {
        let r = Command::new(tmp.join(bin)).env_clear().output().unwrap();
        assert!(!r.status.success(), "{bin} should trap");
        let stderr = String::from_utf8_lossy(&r.stderr);
        assert!(
            stderr.contains(expected_err),
            "{bin} stderr missing {expected_err}: {stderr}"
        );
    }

    // Verify ELF64 .o, AArch64 ELF64, and WASM32 outputs.
    let obj_h = Command::new("readelf")
        .args(["-h", "-r"])
        .arg(tmp.join("t_obj.o"))
        .output()
        .unwrap();
    assert!(obj_h.status.success());
    let obj_txt = String::from_utf8_lossy(&obj_h.stdout);
    assert!(obj_txt.contains("REL (Relocatable file)"), "{obj_txt}");
    assert!(obj_txt.contains("R_X86_64_PLT32"), "{obj_txt}");

    let arm_h = Command::new("readelf")
        .args(["-h"])
        .arg(tmp.join("t_arm64"))
        .output()
        .unwrap();
    assert!(arm_h.status.success());
    let arm_txt = String::from_utf8_lossy(&arm_h.stdout);
    assert!(arm_txt.contains("EXEC (Executable file)"), "{arm_txt}");
    assert!(arm_txt.contains("AArch64"), "{arm_txt}");

    let wasm = std::fs::read(tmp.join("t_mod.wasm")).unwrap();
    assert_eq!(&wasm[..8], b"\0asm\x01\0\0\0");
    assert!(wasm.len() > 24);

    let _ = std::fs::remove_dir_all(&tmp);
}
