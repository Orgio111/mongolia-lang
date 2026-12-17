#![cfg(all(unix, target_endian = "little"))]
use mn_core::engine::{
    resident::{Dtype, ResidentSession},
    Arg,
};
use mn_core::simd::{quantize_bf16, quantize_fp16};
use std::path::Path;

fn session() -> ResidentSession {
    let worker = std::env::var_os("MN_CUDA_WORKER").expect("set MN_CUDA_WORKER");
    ResidentSession::new(Path::new(&worker)).unwrap()
}

#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn dynamic_strided_reshape_and_rank_three_add() {
    let mut s = session();
    // Two padded rows starting at offset one, transposed to 3 x 2.
    let backing = [-1., 1., 2., 3., -1., 4., 5., 6., -1.];
    let x = s.upload_dyn_strided(&[3, 2], &[1, 4], 1, &backing).unwrap();
    let before = s.telemetry().unwrap();
    let view = s.reshape_dyn(&x, &[1, 3, 2]).unwrap();
    assert_eq!(x.shape(), &[3, 2]);
    assert_eq!(view.shape(), &[1, 3, 2]);
    assert_eq!(s.telemetry().unwrap(), before);
    let y = s
        .upload_dyn(&Arg::TensorDyn {
            shape: vec![1, 3, 2],
            data: vec![10., 20., 30., 40., 50., 60.],
        })
        .unwrap();
    let sum = s.add_dyn(&view, &y).unwrap();
    let t = s.telemetry().unwrap();
    assert_eq!(
        (t.h2d_bytes, t.d2h_bytes, t.launches, t.work),
        (96, 0, 1, 6)
    );
    s.release_dyn(&view).unwrap();
    assert!(s.download_dyn(&x).is_err());
    assert!(s.reshape_dyn(&x, &[6]).is_err());
    let Arg::TensorDyn { shape, data } = s.download_dyn(&sum).unwrap() else {
        panic!("expected TensorDyn")
    };
    assert_eq!(shape, [1, 3, 2]);
    assert_eq!(data, [11., 24., 32., 45., 53., 66.]);
    s.release_dyn(&y).unwrap();
    s.release_dyn(&sum).unwrap();
    let t = s.telemetry().unwrap();
    assert_eq!((t.live_bytes, t.d2h_bytes), (0, 48));
    s.close().unwrap();
}

#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn dynamic_invalid_shapes_and_views_stay_local() {
    let mut s = session();
    let x = s
        .upload_dyn(&Arg::TensorDyn {
            shape: vec![2, 3],
            data: vec![1.; 6],
        })
        .unwrap();
    let before = s.telemetry().unwrap();
    for shape in [
        vec![],
        vec![2, 0, 3],
        vec![1; 5],
        vec![usize::MAX, 2],
        vec![2, 2],
    ] {
        assert!(s.reshape_dyn(&x, &shape).is_err());
        assert!(s
            .upload_dyn(&Arg::TensorDyn {
                shape,
                data: vec![]
            })
            .is_err());
    }
    for shape in [&[3, 2][..], &[6], &[1, 2, 3]] {
        let alias = s.reshape_dyn(&x, shape).unwrap();
        assert!(s.add_dyn(&x, &alias).is_err());
    }
    assert!(s.upload_dyn_strided(&[0], &[1], 0, &[]).is_err());
    assert!(s.upload_dyn_strided(&[2], &[], 0, &[1., 2.]).is_err());
    assert!(s.upload_dyn_strided(&[2], &[2], 0, &[1., 2.]).is_err());
    assert!(s
        .upload_dyn_strided(&[2], &[usize::MAX], 1, &[1., 2.])
        .is_err());
    assert_eq!(s.telemetry().unwrap(), before);
    s.release_dyn(&x).unwrap();
    s.close().unwrap();
}

#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn dynamic_matmul_after_reshape() {
    let mut s = session();
    let base = s
        .upload_dyn(&Arg::TensorDyn {
            shape: vec![6],
            data: vec![1., 2., 3., 4., 5., 6.],
        })
        .unwrap();
    let a = s.reshape_dyn(&base, &[2, 3]).unwrap();
    let b = s.reshape_dyn(&base, &[3, 2]).unwrap();
    let product = s.matmul_dyn(&a, &b).unwrap();
    assert_eq!(product.shape(), &[2, 2]);
    let t = s.telemetry().unwrap();
    assert_eq!(
        (t.h2d_bytes, t.d2h_bytes, t.launches, t.work, t.allocations),
        (48, 0, 1, 12, 2)
    );
    let doubled = s.add_dyn(&product, &product).unwrap();
    let Arg::TensorDyn { data, shape } = s.download_dyn(&doubled).unwrap() else {
        panic!("expected TensorDyn")
    };
    assert_eq!(shape, [2, 2]);
    assert_eq!(data, [44., 56., 98., 128.]);
    s.close().unwrap();
}

#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn dynamic_batched_matmul_chain() {
    let mut s = session();
    let a = s
        .upload_dyn(&Arg::TensorDyn {
            shape: vec![2, 2, 2, 3],
            data: (1..=24).map(f64::from).collect(),
        })
        .unwrap();
    let b = s
        .upload_dyn(&Arg::TensorDyn {
            shape: vec![2, 2, 3, 1],
            data: vec![1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 1., 1.],
        })
        .unwrap();
    let product = s.matmul_dyn(&a, &b).unwrap();
    assert_eq!(product.shape(), &[2, 2, 2, 1]);
    let t = s.telemetry().unwrap();
    assert_eq!(
        (t.launches, t.work, t.allocations, t.live_bytes),
        (4, 24, 3, 352)
    );
    let row = s.reshape_dyn(&product, &[4, 1, 2]).unwrap();
    let col = s.reshape_dyn(&product, &[4, 2, 1]).unwrap();
    let squares = s.matmul_dyn(&row, &col).unwrap();
    let t = s.telemetry().unwrap();
    eprintln!("batched chain: {t:?}");
    assert_eq!(
        (t.launches, t.work, t.allocations, t.h2d_bytes, t.d2h_bytes),
        (8, 32, 4, 288, 0)
    );
    let Arg::TensorDyn { shape, data } = s.download_dyn(&squares).unwrap() else {
        panic!("expected TensorDyn")
    };
    assert_eq!(shape, [4, 1, 1]);
    // Batch pairs: (1,4), (8,11), (15,18), (60,69).
    assert_eq!(data, [17., 185., 549., 8361.]);
    for h in [&a, &b, &product, &squares] {
        s.release_dyn(h).unwrap();
    }
    assert_eq!(s.telemetry().unwrap().live_bytes, 0);
    s.close().unwrap();
}

#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn dynamic_matmul_rejects_invalid_shapes_and_work() {
    let mut s = session();
    let x = s
        .upload_dyn(&Arg::TensorDyn {
            shape: vec![2, 100, 100],
            data: vec![1.; 20000],
        })
        .unwrap();
    let before = s.telemetry().unwrap();
    for (left, right) in [
        (&[20000][..], &[20000][..]),
        (&[100, 200], &[100, 200]),
        (&[1, 2, 100, 100], &[2, 1, 100, 100]),
        (&[2, 100, 100], &[2, 100, 100]),
        (&[20000, 1], &[1, 20000]),
    ] {
        let a = s.reshape_dyn(&x, left).unwrap();
        let b = s.reshape_dyn(&x, right).unwrap();
        assert!(s.matmul_dyn(&a, &b).is_err());
    }
    assert_eq!(s.telemetry().unwrap(), before);
    // Each request fits alone, but the second exceeds the session work budget.
    let a = s.reshape_dyn(&x, &[2, 50, 200]).unwrap();
    let b = s
        .upload_dyn(&Arg::TensorDyn {
            shape: vec![2, 200, 30],
            data: vec![1.; 12000],
        })
        .unwrap();
    s.matmul_dyn(&a, &b).unwrap();
    assert_eq!(s.telemetry().unwrap().work, 600000);
    assert!(s.matmul_dyn(&a, &b).is_err());
    assert!(s.telemetry().is_err());
}

#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn mixed_precision_resident_chains() {
    for dtype in [Dtype::BF16, Dtype::FP16] {
        let mut s = session();
        let bf16 = dtype == Dtype::BF16;
        let upload = if bf16 {
            ResidentSession::upload_bf16
        } else {
            ResidentSession::upload_fp16
        };
        let download = if bf16 {
            ResidentSession::download_bf16
        } else {
            ResidentSession::download_fp16
        };
        let quantize = if bf16 { quantize_bf16 } else { quantize_fp16 };
        // Rounding each partial sum to input precision would lose the 1.
        let x = upload(&mut s, 2, 3, &quantize(&[4096., 1., -4096., 0.5, -2., 3.])).unwrap();
        let y = upload(&mut s, 3, 2, &quantize(&[1., 0., 1., 2., 1., -1.])).unwrap();
        let product = s.matmul(&x, &y).unwrap();
        let doubled = s.add(&product, &product).unwrap();
        assert_eq!(doubled.dtype(), dtype);
        assert_eq!(doubled.shape(), (2, 2));
        let t = s.telemetry().unwrap();
        eprintln!("{dtype:?}: {t:?}");
        assert_eq!(
            (
                t.h2d_bytes,
                t.d2h_bytes,
                t.live_bytes,
                t.allocations,
                t.launches,
                t.work
            ),
            (24, 0, 40, 4, 2, 16)
        );
        assert_eq!(
            download(&mut s, &doubled).unwrap(),
            quantize(&[2., 8192., 3., -14.])
        );
        assert_eq!(s.telemetry().unwrap().d2h_bytes, 8);
        for h in [&x, &y, &product, &doubled] {
            s.release(h).unwrap();
        }
        assert!(download(&mut s, &doubled).is_err());
        let bits = [0x8000, 0x0001, 0x7fff, 0xffff];
        let raw = upload(&mut s, 1, 4, &bits).unwrap();
        assert_eq!(download(&mut s, &raw).unwrap(), bits);
        s.release(&raw).unwrap();
        let reused = s.upload(1, 1, &[9.]).unwrap();
        assert_eq!(s.download(&reused).unwrap(), [9.]);
        assert_eq!(s.telemetry().unwrap().reuses, 2);
        s.close().unwrap();
    }
}

#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn resident_dtype_checks_are_local() {
    let mut s = session();
    let a = s.upload_bf16(1, 1, &[0x3f80]).unwrap();
    let b = s.upload_fp16(1, 1, &[0x3c00]).unwrap();
    let c = s.upload(1, 1, &[1.]).unwrap();
    let t = s.telemetry().unwrap();
    assert!(s.upload_fp16(1, 2, &[0]).is_err());
    assert!(s.upload_bf16(0, 2, &[]).is_err());
    assert!(s.matmul(&a, &b).is_err());
    assert!(s.add(&b, &c).is_err());
    assert!(s.download_fp16(&a).is_err());
    assert!(s.download_bf16(&b).is_err());
    assert!(s.download(&a).is_err());
    assert!(s.sum(&b).is_err());
    assert!(s.broadcast_add(&a, &a).is_err());
    assert_eq!(s.telemetry().unwrap(), t);
    s.close().unwrap();
}

#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn resident_reductions_and_broadcast() {
    let mut s = session();
    let x = s.upload(2, 3, &[1., 2., 3., 4., 5., 6.]).unwrap();
    let row = s.sum_axis(&x, 0).unwrap();
    let col = s.sum_axis(&x, 1).unwrap();
    assert_eq!(row.shape(), (1, 3));
    assert_eq!(col.shape(), (2, 1));
    assert!(s.sum_axis(&x, 2).is_err());
    assert!(s.add(&row, &col).is_err());
    let grid = s.broadcast_add(&col, &row).unwrap();
    let scalar = s.sum(&grid).unwrap();
    let result = s.broadcast_add(&scalar, &grid).unwrap();
    let t = s.telemetry().unwrap();
    assert_eq!(
        (t.h2d_bytes, t.d2h_bytes, t.launches, t.work),
        (48, 0, 5, 30)
    );
    assert_eq!(s.download(&scalar).unwrap(), [105.]);
    assert_eq!(
        s.download(&result).unwrap(),
        [116., 118., 120., 125., 127., 129.]
    );
    let cancel = s.upload(1, 3, &[1e20, 1., -1e20]).unwrap();
    let strict = s.sum(&cancel).unwrap();
    assert_eq!(s.download(&strict).unwrap(), [0.]);
    s.close().unwrap();
}

#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn dynamic_broadcast_and_middle_axis_sum() {
    let mut s = session();
    let a = s
        .upload_dyn(&Arg::TensorDyn {
            shape: vec![2, 1, 2, 1],
            data: vec![1., 2., 3., 4.],
        })
        .unwrap();
    let b = s
        .upload_dyn(&Arg::TensorDyn {
            shape: vec![3, 1, 2],
            data: vec![10., 20., 30., 40., 50., 60.],
        })
        .unwrap();
    let bad = s.reshape_dyn(&b, &[2, 3]).unwrap();
    assert!(s.broadcast_add_dyn(&b, &bad).is_err());
    assert!(s.sum_dyn(&a, Some(4)).is_err());
    let grid = s.broadcast_add_dyn(&a, &b).unwrap();
    assert_eq!(grid.shape(), &[2, 3, 2, 2]);
    let sums = s.sum_dyn(&grid, Some(1)).unwrap();
    assert_eq!(sums.shape(), &[2, 1, 2, 2]);
    let total = s.sum_dyn(&sums, None).unwrap();
    assert_eq!(total.shape(), &[1, 1, 1, 1]);
    let t = s.telemetry().unwrap();
    assert_eq!(
        (t.h2d_bytes, t.d2h_bytes, t.launches, t.work),
        (80, 0, 3, 56)
    );
    let Arg::TensorDyn { data, .. } = s.download_dyn(&sums).unwrap() else {
        panic!("expected TensorDyn")
    };
    assert_eq!(data, [93., 123., 96., 126., 99., 129., 102., 132.]);
    let Arg::TensorDyn { data, .. } = s.download_dyn(&total).unwrap() else {
        panic!("expected TensorDyn")
    };
    assert_eq!(data, [900.]);
    s.close().unwrap();
}

fn near(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= 1e-12 * (1. + b.abs()),
            "cell {i}: {a} != {b}"
        );
    }
}

#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn linear_backward_adamw_multistep() {
    let mut s = session();
    let x = [1., -2., 0.5, 0.25, 3., -1.];
    let mut w = [0.3, -0.1, 0.7, 0.2, -0.5, 0.4];
    let mut m = [0.; 6];
    let mut v = [0.; 6];
    let input = s.upload(2, 3, &x).unwrap();
    let weights = s.upload(3, 2, &w).unwrap();
    let alias = weights.clone();
    for step in 1..=5 {
        // L = ||X W||² / 2, so upstream dY is the resident forward result.
        let y = s.matmul(&input, &weights).unwrap();
        let (dx, dw) = s.linear_backward(&input, &weights, &y).unwrap();
        assert_eq!(dx.shape(), (2, 3));
        assert_eq!(dw.shape(), (3, 2));
        let rate = 0.02 / f64::from(step);
        assert_eq!(s.adamw_step(&weights, &dw, rate).unwrap(), step);
        let mut cpu_dx = [0.; 6];
        let mut cpu_dw = [0.; 6];
        for i in 0..2 {
            for j in 0..2 {
                let dy: f64 = (0..3).map(|p| x[i * 3 + p] * w[p * 2 + j]).sum();
                for p in 0..3 {
                    cpu_dx[i * 3 + p] += dy * w[p * 2 + j];
                    cpu_dw[p * 2 + j] += x[i * 3 + p] * dy;
                }
            }
        }
        for i in 0..6 {
            m[i] = 0.9 * m[i] + 0.1 * cpu_dw[i];
            v[i] = 0.999 * v[i] + 0.001 * cpu_dw[i].powi(2);
            let mh = m[i] / (1. - 0.9_f64.powi(step as i32));
            let vh = v[i] / (1. - 0.999_f64.powi(step as i32));
            w[i] = w[i] * (1. - rate * 0.01) - rate * mh / (vh.sqrt() + 1e-8);
        }
        let t = s.telemetry().unwrap();
        assert_eq!(
            (t.h2d_bytes, t.d2h_bytes, t.launches, t.work),
            (96, 0, 3 * u64::from(step), 42 * u64::from(step))
        );
        assert_eq!(t.live_bytes, 320);
        if step == 5 {
            eprintln!("five resident training steps: {t:?}");
            near(&s.download(&dx).unwrap(), &cpu_dx);
            near(&s.download(&dw).unwrap(), &cpu_dw);
            near(&s.download(&alias).unwrap(), &w);
            let (gm, gv) = s.download_adamw_moments(&weights).unwrap();
            near(&gm, &m);
            near(&gv, &v);
        }
        for h in [&y, &dx, &dw] {
            s.release(h).unwrap();
        }
        assert_eq!(s.telemetry().unwrap().live_bytes, 192);
    }
    assert_eq!(s.telemetry().unwrap().d2h_bytes, 240);
    s.release(&weights).unwrap();
    s.release(&input).unwrap();
    assert_eq!(s.telemetry().unwrap().live_bytes, 0);
    s.close().unwrap();
}

#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn adamw_nonfinite_is_transactional() {
    let mut s = session();
    let w = s.upload(1, 2, &[0.25, -0.5]).unwrap();
    let g = s.upload(1, 2, &[0.1, -0.2]).unwrap();
    assert_eq!(s.adamw_step(&w, &g, 0.01).unwrap(), 1);
    let before = s.download(&w).unwrap();
    let moments = s.download_adamw_moments(&w).unwrap();
    for bad in [f64::NAN, f64::INFINITY, f64::MAX] {
        let invalid = s.upload(1, 2, &[42., bad]).unwrap();
        let t = s.telemetry().unwrap();
        assert!(s.adamw_step(&w, &invalid, 0.01).is_err());
        let after = s.telemetry().unwrap();
        assert_eq!(
            (after.live_bytes, after.work, after.launches),
            (t.live_bytes, t.work + 2, t.launches + 1)
        );
        assert_eq!(s.download(&w).unwrap(), before);
        assert_eq!(s.download_adamw_moments(&w).unwrap(), moments);
        s.release(&invalid).unwrap();
    }
    assert_eq!(s.adamw_step(&w, &g, 0.01).unwrap(), 2);
    s.release(&w).unwrap();
    assert_eq!(s.telemetry().unwrap().live_bytes, 16);
    let new_w = s.upload(1, 2, &[1., 2.]).unwrap();
    assert_eq!(s.adamw_step(&new_w, &g, 0.01).unwrap(), 1);
    s.close().unwrap();
}

#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn training_rejects_bad_operands_and_overflow() {
    let mut s = session();
    let x = s.upload(1, 1, &[f64::MAX]).unwrap();
    let w = s.upload(1, 2, &[0.25, 0.5]).unwrap();
    let dy = s.upload(1, 2, &[1., 2.]).unwrap();
    let half = s.upload_fp16(1, 2, &[0, 0]).unwrap();
    let big = s.upload(100, 100, &[0.; 10000]).unwrap();
    let t = s.telemetry().unwrap();
    assert!(s.linear_backward(&x, &w, &x).is_err());
    assert!(s.linear_backward(&x, &w, &half).is_err());
    assert!(s.linear_backward(&big, &big, &big).is_err());
    for rate in [0., -0.1, 1.01, f64::NAN, f64::INFINITY] {
        assert!(s.adamw_step(&w, &dy, rate).is_err());
    }
    for g in [&w, &x, &half] {
        assert!(s.adamw_step(&w, g, 0.1).is_err());
    }
    assert_eq!(s.telemetry().unwrap(), t);
    assert!(s.linear_backward(&x, &w, &dy).is_err());
    let after = s.telemetry().unwrap();
    assert_eq!(
        (
            after.live_bytes,
            after.work,
            after.launches,
            after.d2h_bytes
        ),
        (t.live_bytes, 4, 1, 0)
    );
    assert_eq!(s.download(&w).unwrap(), [0.25, 0.5]);
    s.close().unwrap();
}

#[test]
fn missing_worker_is_not_a_cpu_fallback() {
    assert!(ResidentSession::new(Path::new("")).is_err());
}

#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn resident_chain() {
    let mut s = session();
    let x = s.upload(2, 3, &[1., 2., 3., 4., 5., 6.]).unwrap();
    let y = s.upload(3, 2, &[1., 2., 3., 4., 5., 6.]).unwrap();
    let doubled = s.add(&x, &x).unwrap();
    let product = s.matmul(&doubled, &y).unwrap();
    assert_eq!(product.shape(), (2, 2));
    let t = s.telemetry().unwrap();
    assert_eq!(
        (t.h2d_bytes, t.d2h_bytes, t.launches, t.work),
        (96, 0, 2, 18)
    );
    assert_eq!(
        (t.live_bytes, t.reserved_bytes, t.allocations),
        (176, 176, 4)
    );
    s.release(&doubled).unwrap();
    let again = s.add(&x, &x).unwrap();
    assert!(s.download(&doubled).is_err());
    assert!(s.release(&doubled).is_err());
    assert_eq!(s.download(&product).unwrap(), [44., 56., 98., 128.]);
    for h in [&x, &y, &product, &again] {
        s.release(h).unwrap();
    }
    let t = s.telemetry().unwrap();
    eprintln!("{t:?}");
    assert_eq!(
        (t.live_bytes, t.peak_reserved_bytes, t.allocations, t.reuses),
        (0, 176, 4, 1)
    );
    assert_eq!((t.h2d_bytes, t.d2h_bytes, t.launches), (96, 32, 3));
    s.close().unwrap();
}

#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn invalid_inputs_and_foreign_handles() {
    let mut s = session();
    let mut other = session();
    assert!(s.upload(usize::MAX, 2, &[]).is_err());
    assert!(s.upload(0, 1, &[]).is_err());
    assert!(s.upload(1, 1, &[]).is_err());
    let a = s.upload(1, 2, &[2., 3.]).unwrap();
    let b = s.upload(1, 1, &[1.]).unwrap();
    let foreign = other.upload(1, 2, &[1., 1.]).unwrap();
    assert!(s.add(&a, &foreign).is_err());
    assert!(s.release(&foreign).is_err());
    assert!(s.add(&a, &b).is_err());
    assert!(s.matmul(&a, &b).is_err());
    assert_eq!(s.download(&a).unwrap(), [2., 3.]);
    s.close().unwrap();
    other.close().unwrap();
}

#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn slot_limit_is_terminal() {
    let mut s = session();
    for _ in 0..64 {
        s.upload(1, 1, &[0.]).unwrap();
    }
    assert!(s.upload(1, 1, &[0.]).is_err());
    assert!(s.telemetry().is_err());
}

#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn cumulative_work_limit() {
    let mut s = session();
    let a = s.upload(100, 100, &[1.; 10000]).unwrap();
    let b = s.matmul(&a, &a).unwrap();
    assert_eq!(s.telemetry().unwrap().work, 1000000);
    assert!(s.add(&b, &a).is_err());
}
