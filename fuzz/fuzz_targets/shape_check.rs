#![no_main]

use libfuzzer_sys::fuzz_target;
use mn_core::{engine::verifiers::verify_tensor_type, frontend::Type, shape};

fuzz_target!(|bytes: &[u8]| {
    if bytes.len() < 4 {
        return;
    }
    let rank_a = (bytes[0] as usize % 5).max(1);
    let rank_b = (bytes[1] as usize % 5).max(1);
    let mut a = Vec::with_capacity(rank_a);
    let mut b = Vec::with_capacity(rank_b);
    for i in 0..rank_a {
        a.push(bytes.get(2 + i).copied().unwrap_or(1) as usize);
    }
    for i in 0..rank_b {
        b.push(bytes.get(2 + rank_a + i).copied().unwrap_or(1) as usize);
    }
    let _ = shape::ShapeIR::static_shape(a.clone());
    let _ = shape::broadcast_shapes(&a, &b);
    let _ = shape::matmul_shapes(&a, &b);
    let _ = verify_tensor_type(&Type::Tensor(a[0], b[0]), 65_536);
});
