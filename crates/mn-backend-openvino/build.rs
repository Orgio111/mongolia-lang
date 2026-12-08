use std::{env, path::PathBuf, process::Command};
fn main() {
    println!("cargo:rerun-if-env-changed=OPENVINO_ROOT");
    println!("cargo:rerun-if-changed=bridge.c");
    if env::var_os("CARGO_FEATURE_SDK").is_none() {
        return;
    }
    let sdk = PathBuf::from(
        env::var_os("OPENVINO_ROOT")
            .expect("set OPENVINO_ROOT to the OpenVINO 2025.4.0 SDK directory"),
    );
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let lib = sdk.join("libs");
    let obj = out.join("bridge.o");
    assert!(Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-fPIC", "-O2", "-c", "bridge.c", "-I"])
        .arg(sdk.join("include"))
        .arg("-o")
        .arg(&obj)
        .status()
        .unwrap()
        .success());
    assert!(Command::new("ar")
        .arg("rcs")
        .arg(out.join("libmn_ov.a"))
        .arg(obj)
        .status()
        .unwrap()
        .success());
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=mn_ov");
    println!("cargo:rustc-link-lib=dylib:+verbatim=libopenvino_c.so.2540");
}
