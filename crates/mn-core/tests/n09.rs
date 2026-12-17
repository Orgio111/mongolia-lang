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

fn bf16(v: f32) -> u16 {
    let bits = v.to_bits().wrapping_add(0x7FFF + ((v.to_bits() >> 16) & 1));
    (bits >> 16) as u16
}
fn f32_bf16(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}
fn f16(v: f32) -> u16 {
    // Delegate via print-free scalar path: use f32->f16 through source cast is
    // overkill; mirror values::f16_from_f32 by round-tripping known values in
    // tests below using bf16-independent helper.
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut exp = ((bits >> 23) & 0xff) as i32;
    let mut frac = bits & 0x7fffff;
    if exp == 0xff {
        return sign | 0x7c00 | if frac != 0 { 0x200 } else { 0 };
    }
    exp -= 112;
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        frac |= 0x800000;
        let shift = (14 - exp) as u32;
        let half_frac = frac >> shift;
        let rem = frac & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let rounded = half_frac
            + if rem > halfway || (rem == halfway && (half_frac & 1) == 1) {
                1
            } else {
                0
            };
        return sign | (rounded as u16);
    }
    let half_frac = frac >> 13;
    let rem = frac & 0x1fff;
    let rounded = half_frac
        + if rem > 0x1000 || (rem == 0x1000 && (half_frac & 1) == 1) {
            1
        } else {
            0
        };
    if rounded == 0x400 {
        if exp == 30 {
            return sign | 0x7c00;
        }
        return sign | (((exp + 1) as u16) << 10);
    }
    sign | (((exp as u16) << 10) | (rounded as u16))
}
fn f32_f16(v: u16) -> f32 {
    let sign = ((v >> 15) & 1) as u32;
    let exp = ((v >> 10) & 0x1f) as i32;
    let frac = (v & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e = -14i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}
fn parse_out(s: &str) -> Vec<Vec<f32>> {
    s.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split("], [")
        .map(|row| {
            row.trim_matches(|c| c == '[' || c == ']')
                .split(", ")
                .map(|x| x.trim().parse::<f32>().unwrap())
                .collect()
        })
        .collect()
}
fn close(a: &[Vec<f32>], b: &[Vec<f32>], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (ra, rb) in a.iter().zip(b) {
        assert_eq!(ra.len(), rb.len());
        for (x, y) in ra.iter().zip(rb) {
            assert!(
                (x - y).abs() <= tol * (1.0 + y.abs()),
                "gpu {x} cpu {y} tol {tol}"
            );
        }
    }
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
#[ignore = "requires MN_CUDA_WORKER + sm_89 PTX; run with --ignored"]
fn cuda_bf16_matmul_and_add_match_cpu() {
    let worker = std::env::var_os("MN_CUDA_WORKER")
        .map(std::path::PathBuf::from)
        .expect("MN_CUDA_WORKER not set");
    let src = "fn m(a:Tensor<bf16,[2,3]>,b:Tensor<bf16,[3,2]>){print(a@b);print(a+a);}fn main(){}";
    let prog = parse_source(src).unwrap();
    let checked = engine::validate(&prog).unwrap();
    let a: Vec<u16> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .iter()
        .map(|v| bf16(*v))
        .collect();
    let b: Vec<u16> = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0]
        .iter()
        .map(|v| bf16(*v))
        .collect();
    let args = [
        Arg::TensorBF16 {
            rows: 2,
            cols: 3,
            data: a.clone(),
        },
        Arg::TensorBF16 {
            rows: 3,
            cols: 2,
            data: b,
        },
    ];
    let cpu = checked.call("m", &args).unwrap();
    let gpu = checked.call_cuda("m", &args, &worker).unwrap();
    let (c1, c2) = cpu.split_once('\n').unwrap();
    let (g1, g2) = gpu.split_once('\n').unwrap();
    close(&parse_out(g1), &parse_out(c1), 0.01);
    // a+a shape [2,3] vs a [2,3]: print shows full tensor
    close(&parse_out(g2.trim()), &parse_out(c2.trim()), 0.01);
}
#[test]
#[ignore = "requires MN_CUDA_WORKER + sm_89 PTX; run with --ignored"]
fn cuda_fp16_matmul_and_add_match_cpu() {
    let worker = std::env::var_os("MN_CUDA_WORKER")
        .map(std::path::PathBuf::from)
        .expect("MN_CUDA_WORKER not set");
    let src = "fn m(a:Tensor<f16,[2,3]>,b:Tensor<f16,[3,2]>){print(a@b);print(a+a);}fn main(){}";
    let prog = parse_source(src).unwrap();
    let checked = engine::validate(&prog).unwrap();
    let a: Vec<u16> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .iter()
        .map(|v| f16(*v))
        .collect();
    let b: Vec<u16> = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0]
        .iter()
        .map(|v| f16(*v))
        .collect();
    let args = [
        Arg::TensorFP16 {
            rows: 2,
            cols: 3,
            data: a,
        },
        Arg::TensorFP16 {
            rows: 3,
            cols: 2,
            data: b,
        },
    ];
    let cpu = checked.call("m", &args).unwrap();
    let gpu = checked.call_cuda("m", &args, &worker).unwrap();
    let (c1, c2) = cpu.split_once('\n').unwrap();
    let (g1, g2) = gpu.split_once('\n').unwrap();
    close(&parse_out(g1), &parse_out(c1), 0.002);
    close(&parse_out(g2.trim()), &parse_out(c2.trim()), 0.002);
    let _ = (f32_bf16, f32_f16);
}

#[test]
#[ignore = "requires MN_CUDA_WORKER + sm_89 PTX; run with --ignored"]
fn cuda_persistent_session_resides_across_calls() {
    let worker = std::env::var_os("MN_CUDA_WORKER")
        .map(std::path::PathBuf::from)
        .expect("MN_CUDA_WORKER not set");
    assert!(worker.is_file(), "worker {} missing", worker.display());

    let src = "fn main(){let A=[[1.0,2.0],[3.0,4.0]];let B=[[5.0,6.0],[7.0,8.0]];print(A@B);}";
    let program = parse_source(src).unwrap();
    let checked = engine::validate(&program).unwrap();
    let cpu = checked.run().unwrap();
    assert_eq!(cpu, "[[19.0, 22.0], [43.0, 50.0]]\n");

    let session = checked.persistent_cuda_session(&worker).unwrap();
    // First call: matmul executes on the persistent worker.
    let out1 = session.call_cuda(&checked, "main", &[]).unwrap();
    assert_eq!(out1, cpu);
    // Second call: same worker session, device-resident buffers reused.
    let out2 = session.call_cuda(&checked, "main", &[]).unwrap();
    assert_eq!(out2, cpu);
    // Close releases device memory.
    session.close().unwrap();
}

#[test]
#[ignore = "requires MN_CUDA_WORKER and PTX"]
fn cuda_linear_sgd_step() {
    let worker = std::path::PathBuf::from(std::env::var_os("MN_CUDA_WORKER").unwrap());
    for (dtype, encode) in [("bf16", bf16 as fn(f32) -> u16), ("f16", f16)] {
        let source = r#"fn step(x:Tensor<D,[1,2]>,xt:Tensor<D,[2,1]>,w:Tensor<D,[2,1]>,
            y:Tensor<D,[1,1]>,lr:Tensor<D,[2,1]>) {
            let prediction=x@w;
            let gradient=xt@(prediction-y);
            let updated=w-(lr*gradient);
            print(prediction); print(gradient); print(updated); print(x@updated);
        } fn main(){}"#
            .replace('D', dtype);
        let program = parse_source(&source).unwrap();
        let checked = engine::validate(&program).unwrap();
        let tensor = |rows, cols, x: &[f32]| {
            let data = x.iter().copied().map(encode).collect();
            if dtype == "bf16" {
                Arg::TensorBF16 { rows, cols, data }
            } else {
                Arg::TensorFP16 { rows, cols, data }
            }
        };
        let args = [
            tensor(1, 2, &[1., 2.]),
            tensor(2, 1, &[1., 2.]),
            tensor(2, 1, &[1., 1.]),
            tensor(1, 1, &[1.]),
            tensor(2, 1, &[0.125, 0.125]),
        ];
        let gpu = checked.call_cuda("step", &args, &worker).unwrap();
        assert_eq!(gpu, checked.call("step", &args).unwrap());
        let values: Vec<_> = gpu.lines().flat_map(parse_out).flatten().collect();
        assert_eq!(values, [3., 2., 4., 0.75, 0.5, 1.75]);
    }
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
