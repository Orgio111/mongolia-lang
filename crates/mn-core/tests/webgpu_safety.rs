//! Phase 5 E03: WebGPU/WGSL kernel emitter validation, workgroup/shared-memory/dispatch
//! limit enforcement, overflow rejections, and CPU numerical reference parity tests.

use mn_core::{
    engine::{
        gpu_emitters::{emit_wgsl, validate_wgsl_structure, ALL_GPU_KERNELS},
        kernel::{
            build_tile_plan, execute_tile_kernel_f32, execute_tile_kernel_f64, lower_kernels,
            validate_dispatch, validate_tile_kernel_ir, WgslDeviceLimits,
        },
    },
    frontend,
};

#[test]
fn all_wgsl_emitters_pass_validation_with_zero_noops() {
    for &kind in ALL_GPU_KERNELS {
        let wgsl = emit_wgsl(kind);
        validate_wgsl_structure(&wgsl).unwrap_or_else(|e| panic!("{} failed: {e}", kind.name()));
        assert!(!wgsl.contains("tile_buf[tid] = tile_buf[tid]"));
        assert!(wgsl.contains(kind.name()));
    }
}

#[test]
fn tile_kernel_lowering_limits_dispatch_and_negative_cases() {
    let limits = WgslDeviceLimits::default();
    let src = r#"
@tile(4, 4)
kernel scale_add(x: f32, y: f32) -> f32 {
    return x * 3.0 + y;
}
fn main() {}
"#;
    let prog = frontend::parse(src).unwrap();
    let irs = lower_kernels(&prog);
    assert_eq!(irs.len(), 1);
    validate_tile_kernel_ir(&irs[0], &limits).unwrap();
    assert!(irs[0].gpu_wgsl_ir.contains("arrayLength(&out_buf)"));
    assert!(irs[0].gpu_wgsl_ir.contains("arrayLength(&x)"));

    // Reject invalid identifier.
    let mut bad_name = irs[0].clone();
    bad_name.name = "1bad".into();
    assert!(validate_tile_kernel_ir(&bad_name, &limits)
        .unwrap_err()
        .contains("E_WGSL_NAME"));

    // Reject zero tile.
    let mut zero_tile = irs[0].clone();
    zero_tile.tile = (0, 4);
    assert!(validate_tile_kernel_ir(&zero_tile, &limits)
        .unwrap_err()
        .contains("E_WGSL_TILE"));

    // Reject >256 workgroup invocations.
    let mut big_wg = irs[0].clone();
    big_wg.tile = (32, 32);
    assert!(validate_tile_kernel_ir(&big_wg, &limits)
        .unwrap_err()
        .contains("E_WGSL_LIMIT"));

    // Reject oversized shared memory.
    let mut big_smem = irs[0].clone();
    big_smem.shared_mem_bytes = limits.max_compute_workgroup_storage_size + 4;
    assert!(validate_tile_kernel_ir(&big_smem, &limits)
        .unwrap_err()
        .contains("E_WGSL_LIMIT"));

    // Reject missing out_buf bounds check.
    let mut no_bounds = irs[0].clone();
    no_bounds.gpu_wgsl_ir = no_bounds
        .gpu_wgsl_ir
        .replace("arrayLength(&out_buf)", "total");
    assert!(validate_tile_kernel_ir(&no_bounds, &limits)
        .unwrap_err()
        .contains("E_WGSL_BOUNDS"));

    // Dispatch validations.
    assert_eq!(
        validate_dispatch(10, 12, (4, 4), &limits).unwrap(),
        (3, 3, 1)
    );
    assert!(validate_dispatch(0, 12, (4, 4), &limits).is_err());
    assert!(validate_dispatch(10, 12, (0, 4), &limits).is_err());
    assert!(validate_dispatch(10, 12, (32, 32), &limits).is_err());
    assert!(validate_dispatch(usize::MAX, 2, (4, 4), &limits).is_err());
    assert!(validate_dispatch(1, 65536 * 4, (4, 4), &limits).is_err());
}

#[test]
fn tile_kernel_f32_and_f64_cpu_reference_parity_and_overflow_guards() {
    let elem_src = r#"
@tile(4, 4)
kernel affine(x: f32, y: f32) -> f32 {
    return x * 2.5 - y;
}
fn main() {}
"#;
    let eprog = frontend::parse(elem_src).unwrap();
    let eplan = build_tile_plan(&eprog[0]).unwrap();
    let x32: Vec<f32> = (0..15).map(|i| i as f32 * 0.5).collect();
    let y32: Vec<f32> = (0..15).map(|i| (15 - i) as f32 * 0.25).collect();
    let out32 = execute_tile_kernel_f32(&eplan, &[&x32, &y32], 3, 5, 1).unwrap();
    let x64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();
    let y64: Vec<f64> = y32.iter().map(|&v| f64::from(v)).collect();
    let out64 = execute_tile_kernel_f64(&eplan, &[&x64, &y64], 3, 5, 1).unwrap();
    for i in 0..15 {
        let exp = x64[i] * 2.5 - y64[i];
        assert!((f64::from(out32[i]) - exp).abs() < 1e-6);
        assert!((out64[i] - exp).abs() < 1e-12);
    }

    let mm_src = r#"
@tile(2, 2)
kernel gemm(a: Tensor<f64,[2,3]>, b: Tensor<f64,[3,2]>) -> Tensor<f64,[2,2]> {
    return a @ b;
}
fn main() {}
"#;
    let mprog = frontend::parse(mm_src).unwrap();
    let mplan = build_tile_plan(&mprog[0]).unwrap();
    let mirs = lower_kernels(&mprog);
    validate_tile_kernel_ir(&mirs[0], &WgslDeviceLimits::default()).unwrap();
    let a32 = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b32 = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
    let a64: Vec<f64> = a32.iter().map(|&v| f64::from(v)).collect();
    let b64: Vec<f64> = b32.iter().map(|&v| f64::from(v)).collect();
    assert_eq!(
        execute_tile_kernel_f32(&mplan, &[&a32, &b32], 2, 2, 3).unwrap(),
        vec![58.0, 64.0, 139.0, 154.0]
    );
    assert_eq!(
        execute_tile_kernel_f64(&mplan, &[&a64, &b64], 2, 2, 3).unwrap(),
        vec![58.0, 64.0, 139.0, 154.0]
    );

    // Overflow & shape mismatch rejections.
    assert!(execute_tile_kernel_f32(&mplan, &[&a32, &b32], usize::MAX, 2, 3).is_err());
    assert!(execute_tile_kernel_f64(&mplan, &[&a64, &b64], usize::MAX, 2, 3).is_err());
    assert!(execute_tile_kernel_f32(&mplan, &[&a32, &b32], 2, 2, 4).is_err());
    assert!(execute_tile_kernel_f32(&eplan, &[&x32], 3, 5, 1).is_err());
}
