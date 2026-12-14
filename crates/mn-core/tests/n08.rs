//! N08: hardware builtins (MNBC 9) agree with crate::hardware detection and
//! run identically on interpreter and VM backends.
use mn_core::{
    engine,
    frontend::{self, project::Sources},
    hardware::{detect, CpuFeatures},
};
use std::time::Duration;

fn parse_source(source: &str) -> Result<frontend::Program, frontend::Error> {
    Sources::default().parse(source.to_owned(), |_| {
        Err("unexpected external module".into())
    })
}

fn run(source: &str) -> String {
    let program = parse_source(source).unwrap();
    let checked = engine::validate(&program).unwrap();
    checked.run().unwrap()
}

fn run_vm(source: &str) -> String {
    let program = parse_source(source).unwrap();
    let checked = engine::validate(&program).unwrap();
    checked
        .mir()
        .unwrap()
        .compile(false)
        .unwrap()
        .run()
        .unwrap()
}

fn bool_str(b: bool) -> &'static str {
    if b {
        "true"
    } else {
        "false"
    }
}

#[test]
fn hardware_builtins_match_detection_and_backend_parity() {
    let profile = detect(Duration::from_secs(5));
    let f: CpuFeatures = profile.features;
    let src = "import std::hardware as h;fn main(){print(h::avx2());print(h::fma());print(h::avx_vnni());print(h::cores());print(h::nvcc());}";
    let interp = run(src);
    let vm = run_vm(src);
    assert_eq!(interp, vm, "interpreter/VM parity");
    let expected = format!(
        "{}\n{}\n{}\n{}\n{}\n",
        bool_str(f.avx2),
        bool_str(f.fma),
        bool_str(f.avx_vnni),
        profile.logical_cores,
        bool_str(profile.nvcc_present)
    );
    assert_eq!(interp, expected);
}

#[test]
fn hardware_gpu_name_is_string_from_detection() {
    let profile = detect(Duration::from_secs(5));
    let expected_name = profile
        .gpu
        .as_ref()
        .map(|g| g.0.clone())
        .unwrap_or_default();
    let out = run("import std::hardware as h;fn main(){print(h::gpu_name());}");
    assert_eq!(out, format!("{expected_name}\n"));
    let vm = run_vm("import std::hardware as h;fn main(){print(h::gpu_name());}");
    assert_eq!(out, vm);
}

#[test]
fn hardware_builtins_reject_arguments() {
    // arity/type checking happens in the frontend checker: calling with an
    // argument must be a type error, not silently accepted.
    let src = "import std::hardware as h;fn main(){print(h::avx2(1));}";
    assert!(parse_source(src).is_err());
}

#[test]
fn simd_dispatch_uses_detected_features() {
    use mn_core::simd::{fp32_kernel, int8_kernel, KernelKind};
    let profile = detect(Duration::from_secs(5));
    let f = profile.features;
    let want_fp = if f.avx2 && f.fma {
        KernelKind::Avx2Fma
    } else if f.avx2 {
        KernelKind::Avx2
    } else {
        KernelKind::Scalar
    };
    assert_eq!(fp32_kernel(&f), want_fp);
    let want_i8 = if f.avx_vnni {
        KernelKind::AvxVnni
    } else if f.avx2 {
        KernelKind::Avx2
    } else {
        KernelKind::Scalar
    };
    assert_eq!(int8_kernel(&f), want_i8);
}
