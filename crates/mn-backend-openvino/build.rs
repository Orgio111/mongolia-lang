use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

fn find_library(lib_dir: &Path, soname_stem: &str) -> Option<PathBuf> {
    // Accept unversioned link names (libopenvino_c.so) and versioned sonames
    // (libopenvino_c.so.2540, .so.2650, ...). Prefer the newest versioned file
    // so a host with several SDKs resolves deterministically.
    let mut versioned: Vec<(u64, PathBuf)> = Vec::new();
    for entry in fs::read_dir(lib_dir).ok()? {
        let entry = entry.ok()?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name == soname_stem {
            return Some(entry.path());
        }
        if let Some(rest) = name.strip_prefix(&format!("{soname_stem}.")) {
            if let Ok(version) = rest.parse::<u64>() {
                versioned.push((version, entry.path()));
            }
        }
    }
    versioned.sort_by_key(|(v, _)| *v);
    versioned.pop().map(|(_, p)| p)
}

fn resolve_sdk_layout(sdk: &Path) -> Result<(PathBuf, PathBuf, PathBuf, PathBuf), String> {
    // Support both the historical extracted SDK layout and the official
    // OpenVINO archive layout (`runtime/include`, `runtime/lib/intel64`), plus
    // a system install (/usr: include/ + lib/). Library versions are detected
    // from the directory, not hardcoded, so 2025.4 (2540) and 2026.5 (2650) SDKs
    // both resolve.
    let candidates = [
        (sdk.join("include"), sdk.join("libs")),
        (sdk.join("include"), sdk.join("lib/intel64")),
        (sdk.join("runtime/include"), sdk.join("runtime/lib/intel64")),
        (sdk.join("include"), sdk.join("lib")),
    ];

    for (include, lib) in candidates {
        let header = include.join("openvino/c/openvino.h");
        if !header.is_file() || !lib.is_dir() {
            continue;
        }
        if let (Some(c_library), Some(core_library)) = (
            find_library(&lib, "libopenvino_c.so"),
            find_library(&lib, "libopenvino.so"),
        ) {
            return Ok((include, lib, c_library, core_library));
        }
    }

    Err(format!(
        "OpenVINO SDK layout not found under {}; expected include/openvino/c/openvino.h plus libopenvino_c.so and libopenvino.so in libs, lib/intel64, runtime/lib/intel64, or lib",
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
        .ok_or_else(|| "set OPENVINO_ROOT to the OpenVINO SDK directory".to_string())?;
    let (include, lib, c_library, core_library) = resolve_sdk_layout(&sdk)?;
    let header = include.join("openvino/c/openvino.h");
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
        ("OpenVINO C library", &c_library),
        ("OpenVINO core library", &core_library),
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
    // Link by file name so versioned sonames (e.g. libopenvino_c.so.2650)
    // resolve on hosts where only the versioned name exists.
    for library in [&c_library, &core_library] {
        let file_name = library
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| format!("invalid library name: {}", library.display()))?;
        println!("cargo:rustc-link-lib=dylib:+verbatim={file_name}");
    }
    let _ = fs::metadata(&archive).map_err(|error| format!("archive metadata failed: {error}"))?;
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("mn-backend-openvino build error: {error}");
        std::process::exit(1);
    }
}
