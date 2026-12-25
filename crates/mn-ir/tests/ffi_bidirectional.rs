//! Phase 5e bidirectional C ABI / FFI shared-library integration tests:
//! 1. C calling a compiled `.mn` shared library (`libmnmath.so`)
//! 2. `.mn` native executable calling a compiled C shared library (`libchost.so`)
use mn_core::frontend;
use mn_ir::{
    aot::{build_aot, AotOptions, ArtifactKind},
    lower_hir,
};
use std::fs;
use std::process::Command;

#[test]
fn bidirectional_c_and_mn_shared_libraries() {
    let dir = std::env::temp_dir().join(format!("mn-ffi-bidir-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // Direction 1: Compile .mn -> libmnmath.so, then call from C harness compiled by gcc.
    let mn_lib_src = r#"
extern "C" fn mn_compute(a: i64, b: i64) -> i64 {
    return a * b + 7;
}
fn main() {}
"#;
    let prog = frontend::parse(mn_lib_src).unwrap();
    let hir = lower_hir(&prog);
    let mn_so = dir.join("libmnmath.so");
    build_aot(
        &hir,
        "mnmath.mn",
        &mn_so,
        &AotOptions {
            kind: ArtifactKind::SharedLib,
            ..Default::default()
        },
    )
    .expect("build libmnmath.so");

    let c_caller = dir.join("caller.c");
    fs::write(
        &c_caller,
        r#"
#include <stdint.h>
#include <stdio.h>
extern int64_t mn_compute(int64_t a, int64_t b);
int main(void) {
    int64_t r = mn_compute(6, 7);
    if (r != 49) return 1;
    printf("C_CALLS_MN=%ld\n", (long)r);
    return 0;
}
"#,
    )
    .unwrap();
    let caller_bin = dir.join("caller");
    let st = Command::new("gcc")
        .args([
            c_caller.to_str().unwrap(),
            "-L",
            dir.to_str().unwrap(),
            "-lmnmath",
            &format!("-Wl,-rpath,{}", dir.display()),
            "-o",
            caller_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "gcc caller failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    let out1 = Command::new(&caller_bin).output().unwrap();
    assert!(out1.status.success());
    assert_eq!(String::from_utf8_lossy(&out1.stdout), "C_CALLS_MN=49\n");

    // Direction 2: Compile C -> libchost.so, then call from native .mn executable.
    let c_lib = dir.join("chost.c");
    fs::write(
        &c_lib,
        "#include <stdint.h>\nint64_t c_scale_add(int64_t x, int64_t y) { return x * 10 + y; }\n",
    )
    .unwrap();
    let c_so = dir.join("libchost.so");
    let st2 = Command::new("gcc")
        .args([
            "-shared",
            "-fPIC",
            c_lib.to_str().unwrap(),
            "-o",
            c_so.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        st2.status.success(),
        "gcc libchost failed: {}",
        String::from_utf8_lossy(&st2.stderr)
    );

    let mn_app_src = r#"
extern "C" fn c_scale_add(x: i64, y: i64) -> i64;
fn main() {
    let v: i64 = c_scale_add(4, 2);
    print(v);
}
"#;
    let prog2 = frontend::parse(mn_app_src).unwrap();
    let hir2 = lower_hir(&prog2);
    let mn_bin = dir.join("mn_calls_c");
    build_aot(
        &hir2,
        "app.mn",
        &mn_bin,
        &AotOptions {
            kind: ArtifactKind::Executable,
            link_libs: vec!["chost".into()],
            link_dirs: vec![dir.clone()],
            ..Default::default()
        },
    )
    .expect("build mn_calls_c");
    let out2 = Command::new(&mn_bin).output().unwrap();
    assert!(
        out2.status.success(),
        "mn_calls_c failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out2.stdout), "42\n");

    let _ = fs::remove_dir_all(&dir);
}
