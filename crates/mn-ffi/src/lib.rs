#![forbid(unsafe_code)]
//! Universal Polyglot Interop & bindgen layer for Mongolia (`.mn`):
//! C/C++ ABI (`.h`, `_abi.c`), Wasm Component Model (`.wit`, `.mjs`, `.wasm`),
//! Python `ctypes` wrapper & bounded subprocess bridge, and Rust bindings.

pub mod abi;
pub mod c_gen;
pub mod py_gen;
pub mod rust_gen;
pub mod wasm;
pub mod wit_gen;

pub use abi::{FfiModule, ReprCStruct};
pub use c_gen::{generate_c_impl, generate_header};
pub use py_gen::{generate_python_ctypes, invoke_python};
pub use rust_gen::generate_rust_bindings;
pub use wasm::emit_wasm;
pub use wit_gen::{generate_js_wrapper, generate_wit};
