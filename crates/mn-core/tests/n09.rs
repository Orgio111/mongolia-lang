//! N09/N10 evidence: hardware detection, BF16 roundtrip tolerances, and an
//! opt-in CUDA matmul parity test (ignored unless MN_CUDA_WORKER is set).
use mn_core::{
    engine::{self, Arg},
    frontend::{self, project::Sources},
};

fn parse_source(source: &str) -> Result<frontend::Program, frontend::Error> {
    Sources::default().parse(source.to_owned(), |_| {
        Err("unexpected external module".into())
    })
}

#[test]
fn hardware_detection_reports_this_host_truthfully() {
    let profile = mn_core::hardware::detect(std::time::Duration::from_secs(5));
    // At least the portable floor used by the x86-64 baseline.
    assert!(profile.logical_cores >= 1);
    assert!(profile.features.sse2, "x86-64 baseline includes SSE2");
    // Feature implications must hold on every host.
    if profile.features.avx2 {
        assert!(profile.features.avx);
    }
    if profile.features.avx_vnni {
        assert!(profile.features.avx2);
        assert!(profile.features.fma);
    }
    // Rendering always includes the three headline flags.
    let text = mn_core::hardware::render(&profile);
    for key in ["avx2=", "fma=", "avx_vnni=", "logical_cores="] {
        assert!(text.contains(key), "missing {key} in:\n{text}");
    }
}

#[test]
fn bf16_training_representation_roundtrip_within_half_ulp() {
    // BF16 has 8 mantissa bits: roundtrip error <= 2^-9 relative for normal
    // magnitudes (round-to-nearest). This is the mixed-precision storage
    // contract N10 relies on until a native BF16 kernel path exists.
    let src = "fn f(x:f64)->f64{let b=bf16(f32(x));return f64(f32(b));}fn main(){print(f(1.5));print(f(0.1));print(f(-3.25));print(f(1000.0));}";
    let program = parse_source(src).unwrap();
    let checked = engine::validate(&program).unwrap();
    // f64->f32 is exact for these; BF16 must keep 1.5, -3.25 exact and
    // approximate 0.1 / 1000.0 within BF16 tolerance.
    let out = checked.run().unwrap();
    let lines: Vec<f64> = out.lines().map(|l| l.trim().parse().unwrap()).collect();
    assert_eq!(lines[0], 1.5);
    assert_eq!(lines[2], -3.25);
    let rel = |got: f64, want: f64| ((got - want) / want).abs();
    assert!(rel(lines[1], 0.1) < 0.004, "0.1 -> {}", lines[1]);
    assert!(rel(lines[3], 1000.0) < 0.004, "1000 -> {}", lines[3]);
}

#[test]
fn bf16_accumulation_in_f32_preserves_gradient_direction() {
    // Simulate one SGD step in BF16-stored weights with F32 accumulation:
    // w' = bf16(f32(bf16(w)) - lr*g). The update must move w toward the
    // gradient-descent direction (not stall at zero for these magnitudes).
    let src = "fn step(w:f64,g:f64)->f64{let wb=bf16(f32(w));let upd=f32(wb)-f32(0.01)*f32(g);return f64(bf16(upd));}fn main(){print(step(1.0,2.0));print(step(0.5,-1.0));}";
    let program = parse_source(src).unwrap();
    let checked = engine::validate(&program).unwrap();
    let out = checked.run().unwrap();
    let lines: Vec<f64> = out.lines().map(|l| l.trim().parse().unwrap()).collect();
    assert!(
        lines[0] < 1.0 && lines[0] > 0.9,
        "positive gradient must decrease w: {}",
        lines[0]
    );
    assert!(
        lines[1] > 0.5 && lines[1] < 0.6,
        "negative gradient must increase w: {}",
        lines[1]
    );
}

#[test]
#[ignore = "requires MN_CUDA_WORKER + sm_89 PTX; run with --ignored"]
fn cuda_matmul_matches_cpu_reference() {
    let worker = std::env::var_os("MN_CUDA_WORKER")
        .map(std::path::PathBuf::from)
        .expect("MN_CUDA_WORKER not set");
    assert!(worker.is_file(), "worker {} missing", worker.display());
    let src = "fn main(){let A=[[1.0,2.0],[3.0,4.0]];let B=[[5.0,6.0],[7.0,8.0]];print(A@B);}";
    let program = parse_source(src).unwrap();
    let checked = engine::validate(&program).unwrap();
    let cpu = checked.run().unwrap();
    let exe = checked.mir().unwrap().compile(false).unwrap();
    let gpu = exe.run_cuda(&worker).unwrap();
    assert_eq!(gpu, cpu);
    assert_eq!(gpu, "[[19.0, 22.0], [43.0, 50.0]]\n");
}

#[test]
fn arg_tensor_call_rejects_nonfinite_and_mismatched_shapes() {
    let src = "fn entry(p:Tensor<f64,[2,2]>){print(p);}fn main(){}";
    let program = parse_source(src).unwrap();
    let checked = engine::validate(&program).unwrap();
    // finite correct shape works
    let ok = checked.call(
        "entry",
        &[Arg::TensorF64 {
            rows: 2,
            cols: 2,
            data: vec![1.0, 2.0, 3.0, 4.0],
        }],
    );
    assert!(ok.is_ok(), "{ok:?}");
    // non-finite rejected
    let bad = checked.call(
        "entry",
        &[Arg::TensorF64 {
            rows: 2,
            cols: 2,
            data: vec![1.0, f64::NAN, 3.0, 4.0],
        }],
    );
    assert!(bad.is_err());
    // wrong element count rejected
    let bad2 = checked.call(
        "entry",
        &[Arg::TensorF64 {
            rows: 2,
            cols: 2,
            data: vec![1.0, 2.0],
        }],
    );
    assert!(bad2.is_err());
}
