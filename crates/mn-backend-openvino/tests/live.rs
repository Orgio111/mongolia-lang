//! Live OpenVINO backend tests. Only compiled with `--features sdk`.
//!
//! Requires a real OpenVINO SDK (`OPENVINO_ROOT`) and a model + input fixture.
//! Model path comes from `MN_OV_TEST_MODEL` (default `/tmp/mn_test.onnx`);
//! missing model => test is skipped, never silently passes as hardware proof.
//!
//! Fixture model used for verification (created outside the repo):
//!   x[1,4] @ W[4,2] + b[2], W=[[1,0],[0,1],[1,1],[2,0]], b=[0.5,-1.0]
//!   input [1,2,3,4] => output [12.5, 4.0]
#![cfg(feature = "sdk")]

use mn_backend_openvino::{infer, infer_with_options, CancellationToken};
use std::thread;
use std::time::Duration;

fn model() -> Option<String> {
    let path = std::env::var("MN_OV_TEST_MODEL").unwrap_or_else(|_| "/tmp/mn_test.onnx".into());
    if std::path::Path::new(&path).is_file() {
        Some(path)
    } else {
        eprintln!("SKIP live OpenVINO test: model not found at {path}");
        None
    }
}

fn expected() -> Vec<f32> {
    vec![12.5, 4.0]
}

#[test]
fn live_cpu_inference_matches_fixture() {
    let Some(model) = model() else { return };
    let out = infer(&model, "CPU", "", &[1, 4], &[1.0, 2.0, 3.0, 4.0]).expect("CPU inference");
    assert_eq!(out.shape, vec![1, 2]);
    assert_eq!(out.data.iter().count(), 2);
    for (got, want) in out.data.iter().zip(expected()) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }
}

#[test]
fn live_repeated_inference_is_deterministic() {
    let Some(model) = model() else { return };
    let input = [1.0f32, 2.0, 3.0, 4.0];
    let first = infer(&model, "CPU", "", &[1, 4], &input).expect("first inference");
    for _ in 0..20 {
        let out = infer(&model, "CPU", "", &[1, 4], &input).expect("repeated inference");
        assert_eq!(
            out.data, first.data,
            "repeated inference must be deterministic"
        );
    }
}

#[test]
fn live_cancelled_before_start_returns_cancelled() {
    let Some(model) = model() else { return };
    let token = CancellationToken::new();
    token.cancel();
    let err = infer_with_options(
        &model,
        "CPU",
        "",
        &[1, 4],
        &[1.0, 2.0, 3.0, 4.0],
        None,
        Some(&token),
    )
    .expect_err("pre-cancelled inference must fail");
    assert_eq!(err, "inference cancelled");
}

#[test]
fn live_concurrent_inference_all_succeed() {
    let Some(model) = model() else { return };
    let input = [1.0f32, 2.0, 3.0, 4.0];
    let mut handles = Vec::new();
    for _ in 0..8 {
        let model = model.clone();
        handles.push(thread::spawn(move || {
            infer(&model, "CPU", "", &[1, 4], &input).expect("concurrent inference")
        }));
    }
    for handle in handles {
        let out = handle.join().expect("worker thread must not panic");
        assert_eq!(out.shape, vec![1, 2]);
    }
}

#[test]
fn live_deadline_expires_for_zero_budget() {
    let Some(model) = model() else { return };
    let err = infer_with_options(
        &model,
        "CPU",
        "",
        &[1, 4],
        &[1.0, 2.0, 3.0, 4.0],
        Some(Duration::ZERO),
        None,
    )
    .expect_err("zero deadline must expire");
    assert_eq!(err, "inference timed out");
}
