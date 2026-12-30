#![no_main]

use libfuzzer_sys::fuzz_target;
use mn_core::{
    engine::kernel::{
        build_tile_plan, execute_tile_kernel_f32, execute_tile_kernel_f64, lower_kernels,
        validate_dispatch, validate_tile_kernel_ir, WgslDeviceLimits,
    },
    frontend,
};

fuzz_target!(|bytes: &[u8]| {
    if bytes.len() > 4096 {
        return;
    }
    let limits = WgslDeviceLimits::default();
    if bytes.len() >= 4 {
        let _ = validate_dispatch(
            bytes[0] as usize,
            bytes[1] as usize,
            (bytes[2] as usize, bytes[3] as usize),
            &limits,
        );
    }
    if let Ok(source) = std::str::from_utf8(bytes) {
        if let Ok(prog) = frontend::parse(source) {
            for ir in lower_kernels(&prog) {
                let _ = validate_tile_kernel_ir(&ir, &limits);
            }
            for f in &prog {
                if let Some(plan) = build_tile_plan(f) {
                    let zeros32 = [0.0f32; 4];
                    let zeros64 = [0.0f64; 4];
                    let _ = execute_tile_kernel_f32(&plan, &[&zeros32, &zeros32], 2, 2, 2);
                    let _ = execute_tile_kernel_f64(&plan, &[&zeros64, &zeros64], 2, 2, 2);
                }
            }
        }
    }
});
