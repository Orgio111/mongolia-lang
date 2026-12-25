use mn_ffi::{
    emit_wasm, generate_c_impl, generate_header, generate_js_wrapper, generate_python_ctypes,
    generate_rust_bindings, generate_wit, invoke_python, FfiModule,
};
use std::{
    fs,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

fn temp_dir(label: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "mn-ffi-{}-{}-{label}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

const EN_SRC: &str = r#"
import "py:math" as py_math;
extern "C" fn add_i64(a: i64, b: i64) -> i64 {
    return a + b;
}
extern "C" fn fact(n: i64) -> i64 {
    let mut acc: i64 = 1;
    let mut i: i64 = 1;
    while i <= n {
        acc = acc * i;
        i = i + 1;
    }
    return acc;
}
extern "C" fn blend_f64(x: f64, y: f64) -> f64 {
    return x * 0.25 + y * 0.75;
}
"#;

const MN_SRC: &str = r#"
импорт "py:math" гэж py_math;
гадаад "C" функц add_i64(a: бүхэл64, b: бүхэл64) -> бүхэл64 {
    буцаах a + b;
}
гадаад "C" функц fact(n: бүхэл64) -> бүхэл64 {
    хувьсагч өөрчлөгдөх acc: бүхэл64 = 1;
    хувьсагч өөрчлөгдөх i: бүхэл64 = 1;
    зуур i <= n {
        acc = acc * i;
        i = i + 1;
    }
    буцаах acc;
}
гадаад "C" функц blend_f64(x: бодит64, y: бодит64) -> бодит64 {
    буцаах x * 0.25 + y * 0.75;
}
"#;

#[test]
fn bilingual_ffi_modules_emit_identical_artifacts() {
    let m_en = FfiModule::from_source("mathmod", EN_SRC).expect("parse EN");
    let m_mn = FfiModule::from_source("mathmod", MN_SRC).expect("parse MN");
    assert_eq!(m_en.foreign_imports.len(), 1);
    assert_eq!(m_en.foreign_imports[0].target, "py");
    assert_eq!(m_en.foreign_imports[0].module, "math");
    assert_eq!(m_mn.foreign_imports[0].alias, "py_math");
    assert_eq!(
        generate_header(&m_en).unwrap(),
        generate_header(&m_mn).unwrap()
    );
    assert_eq!(
        generate_c_impl(&m_en).unwrap(),
        generate_c_impl(&m_mn).unwrap()
    );
    assert_eq!(generate_wit(&m_en).unwrap(), generate_wit(&m_mn).unwrap());
    assert_eq!(emit_wasm(&m_en).unwrap(), emit_wasm(&m_mn).unwrap());
}

#[test]
fn c_abi_compiles_and_runs_with_gcc() {
    let dir = temp_dir("c");
    let m = FfiModule::from_source("mathmod", EN_SRC).unwrap();
    fs::write(dir.join("mathmod.h"), generate_header(&m).unwrap()).unwrap();
    fs::write(dir.join("mathmod_abi.c"), generate_c_impl(&m).unwrap()).unwrap();
    fs::write(
        dir.join("harness.c"),
        r#"
#include <stdio.h>
#include <math.h>
#include "mathmod.h"
int main(void) {
    if (add_i64(19, 23) != 42) return 1;
    if (fact(6) != 720) return 2;
    if (fabs(blend_f64(4.0, 8.0) - 7.0) > 1e-9) return 3;
    printf("C_OK\n");
    return 0;
}
"#,
    )
    .unwrap();

    let status = Command::new("gcc")
        .current_dir(&dir)
        .args([
            "-std=c99",
            "-Wall",
            "-Werror",
            "mathmod_abi.c",
            "harness.c",
            "-lm",
            "-o",
            "harness",
        ])
        .output()
        .expect("gcc");
    assert!(
        status.status.success(),
        "gcc failed: {}",
        String::from_utf8_lossy(&status.stderr)
    );

    let run = Command::new(dir.join("harness"))
        .output()
        .expect("run harness");
    assert!(run.status.success(), "{run:?}");
    assert_eq!(String::from_utf8(run.stdout).unwrap(), "C_OK\n");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wasm_module_runs_under_node_esm() {
    let dir = temp_dir("wasm");
    let m = FfiModule::from_source("mathmod", EN_SRC).unwrap();
    fs::write(dir.join("mathmod.wit"), generate_wit(&m).unwrap()).unwrap();
    fs::write(dir.join("mathmod.wasm"), emit_wasm(&m).unwrap()).unwrap();
    fs::write(dir.join("mathmod.mjs"), generate_js_wrapper(&m)).unwrap();
    fs::write(
        dir.join("check.mjs"),
        r#"
import { add_i64, fact, blend_f64 } from './mathmod.mjs';
if (add_i64(19n, 23n) !== 42n) process.exit(1);
if (fact(6n) !== 720n) process.exit(2);
if (Math.abs(blend_f64(4.0, 8.0) - 7.0) > 1e-9) process.exit(3);
console.log('WASM_OK');
"#,
    )
    .unwrap();

    let run = Command::new("node")
        .current_dir(&dir)
        .arg("check.mjs")
        .output()
        .expect("node");
    assert!(
        run.status.success(),
        "node failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8(run.stdout).unwrap(), "WASM_OK\n");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn python_ctypes_and_subprocess_bridge_and_rust_bindings() {
    let dir = temp_dir("pyrs");
    let m = FfiModule::from_source("mathmod", EN_SRC).unwrap();
    fs::write(dir.join("mathmod.h"), generate_header(&m).unwrap()).unwrap();
    fs::write(dir.join("mathmod_abi.c"), generate_c_impl(&m).unwrap()).unwrap();
    fs::write(dir.join("mathmod.py"), generate_python_ctypes(&m).unwrap()).unwrap();
    fs::write(
        dir.join("mathmod_bindings.rs"),
        generate_rust_bindings(&m).unwrap(),
    )
    .unwrap();

    // Shared library for Python ctypes
    let cc = Command::new("gcc")
        .current_dir(&dir)
        .args([
            "-std=c99",
            "-shared",
            "-fPIC",
            "mathmod_abi.c",
            "-o",
            "libmathmod.so",
        ])
        .output()
        .expect("gcc -shared");
    assert!(
        cc.status.success(),
        "{}",
        String::from_utf8_lossy(&cc.stderr)
    );

    let py = Command::new("python3")
        .current_dir(&dir)
        .args([
            "-c",
            "import mathmod; lib = mathmod.load('./libmathmod.so'); assert lib.add_i64(19, 23) == 42; assert lib.fact(6) == 720; assert abs(lib.blend_f64(4.0, 8.0) - 7.0) < 1e-9; print('PY_OK')",
        ])
        .output()
        .expect("python3");
    assert!(
        py.status.success(),
        "{}",
        String::from_utf8_lossy(&py.stderr)
    );
    assert_eq!(String::from_utf8(py.stdout).unwrap(), "PY_OK\n");

    // Subprocess Python bridge
    assert_eq!(invoke_python("math", "sqrt", &[144.0]), Ok(12.0));
    assert!(invoke_python("os; rm -rf /", "system", &[]).is_err());

    // Rust bindings compile cleanly
    let rs = Command::new("rustc")
        .current_dir(&dir)
        .args([
            "--crate-type",
            "lib",
            "--edition",
            "2021",
            "mathmod_bindings.rs",
            "-o",
            "libmn_bind.rlib",
        ])
        .output()
        .expect("rustc");
    assert!(
        rs.status.success(),
        "{}",
        String::from_utf8_lossy(&rs.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn repr_c_structs_and_slice_typedefs_compile_in_c() {
    let src = r#"
#[repr(C)]
struct Packet {
    tag: u32,
    len: i64,
}
extern "C" fn sum_slice(s: Vec<i64>) -> i64;
"#;
    let m = FfiModule::from_source("pktmod", src).expect("parse repr(C)");
    assert_eq!(m.repr_c_structs.len(), 1);
    let hdr = generate_header(&m).expect("generate header");
    assert!(hdr.contains("typedef struct { const uint8_t* ptr; int64_t len; } mn_slice_u8_t;"));
    assert!(hdr.contains("typedef struct { const int64_t* ptr; int64_t len; } mn_slice_i64_t;"));
    assert!(hdr.contains("typedef struct {\n    uint32_t tag;\n    int64_t len;\n} Packet;"));
    assert!(hdr.contains("int64_t sum_slice(mn_slice_i64_t s);"));

    let dir = temp_dir("reprc");
    let hp = dir.join("pktmod.h");
    fs::write(&hp, &hdr).unwrap();
    let st = Command::new("gcc")
        .args([
            "-std=c99",
            "-Wall",
            "-Werror",
            "-fsyntax-only",
            "-x",
            "c",
            hp.to_str().unwrap(),
        ])
        .output()
        .expect("gcc syntax check");
    assert!(
        st.status.success(),
        "gcc failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    let _ = fs::remove_dir_all(&dir);
}
