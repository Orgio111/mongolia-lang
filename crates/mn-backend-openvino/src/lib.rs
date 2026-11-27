//! Optional OpenVINO C API adapter. SDK-free builds contain no FFI bindings.
#[cfg(feature = "sdk")]
mod runtime;
#[cfg(feature = "sdk")]
pub use runtime::{devices, infer, submit, Tensor};
