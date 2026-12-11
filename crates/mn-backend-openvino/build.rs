use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

fn resolve_sdk_layout(sdk: &Path) -> Result<(PathBuf, PathBuf), String> {
    // Support both the historical extracted SDK layout and the official
    // OpenVINO archive layout (`runtime/include`, `runtime/lib/intel64`).
    let candidates = [
        (sdk.join("include"), sdk.join("libs")),
        (sdk.join("include"), sdk.join("lib/intel64")),
        (sdk.join("runtime/include"), sdk.join("runtime/lib/intel64")),
    ];

    for (include, lib) in candidates {
        let header = include.join("openvino/c/openvino.h");
        let c_library = lib.join("libopenvino_c.so.2540");
        let core_library = lib.join("libopenvino.so.2540");
        if header.is_file() && c_library.is_file() && core_library.is_file() {
            return Ok((include, lib));
        }
    }

    Err(format!(
        "OpenVINO 2025.4.0 SDK layout not found under {}; expected include/openvino/c/openvino.h plus matching libopenvino_c.so.2540 and libopenvino.so.2540 in libs, lib/intel64, or runtime/include and runtime/lib/intel64",
        sdk.display()
    ))
}

fn run() -> Result<(), String> {
    println!("cargo:rerun-if-env-changed=OPENVINO_ROOT");
    println!("cargo:rerun-if-changed=bridge.c");
    if env::var_os("CARGO_FEATURE_SDK").is_none() {
        return Ok(());
    }

    let sdk = env::var_os("OPENVINO_ROOT")
        .map(PathBuf::from)
        .ok_or_else(|| "set OPENVINO_ROOT to the OpenVINO 2025.4.0 SDK directory".to_string())?;
    let (include, lib) = resolve_sdk_layout(&sdk)?;
    let header = include.join("openvino/c/openvino.h");
    let library = lib.join("libopenvino_c.so.2540");
    let out = env::var_os("OUT_DIR")
        .map(PathBuf::from)
        .ok_or_else(|| "Cargo did not provide OUT_DIR".to_string())?;
    let manifest = env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .ok_or_else(|| "Cargo did not provide CARGO_MANIFEST_DIR".to_string())?;
    let bridge = manifest.join("bridge.c");
    let obj = out.join("bridge.o");
    let archive = out.join("libmn_ov.a");

    for (label, path) in [
        ("OpenVINO header", &header),
        ("OpenVINO C library", &library),
    ] {
        if !path.is_file() {
            return Err(format!("{label} not found: {}", path.display()));
        }
    }

    let cc_status = Command::new("cc")
        .args([
            "-std=c11", "-Wall", "-Wextra", "-Werror", "-fPIC", "-O2", "-c",
        ])
        .arg(&bridge)
        .arg("-I")
        .arg(&include)
        .arg("-o")
        .arg(&obj)
        .status()
        .map_err(|error| format!("failed to start cc: {error}"))?;
    if !cc_status.success() {
        return Err(format!("cc failed with status {cc_status}"));
    }

    let ar_status = Command::new("ar")
        .arg("rcs")
        .arg(&archive)
        .arg(&obj)
        .status()
        .map_err(|error| format!("failed to start ar: {error}"))?;
    if !ar_status.success() {
        return Err(format!("ar failed with status {ar_status}"));
    }
    if !archive.is_file() {
        return Err(format!("ar did not create {}", archive.display()));
    }

    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=mn_ov");
    // The C API library has a runtime dependency on the OpenVINO core
    // library. Link both explicitly so official SDK archives resolve.
    println!("cargo:rustc-link-lib=dylib:+verbatim=libopenvino_c.so.2540");
    println!("cargo:rustc-link-lib=dylib:+verbatim=libopenvino.so.2540");
    let _ = fs::metadata(&archive).map_err(|error| format!("archive metadata failed: {error}"))?;
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("mn-backend-openvino build error: {error}");
        std::process::exit(1);
    }
}
