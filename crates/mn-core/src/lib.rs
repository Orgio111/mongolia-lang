#![warn(unsafe_code)]
pub mod engine;
pub mod frontend;
pub mod hardware;
pub mod model_format;
/// CPU SIMD kernels (N08). Audit boundary: unsafe intrinsics are confined
/// to this module; every other module remains safe-code only.
#[allow(unsafe_code)]
pub mod simd;

pub mod crypto;
pub mod diagnostics;
pub mod shape;
