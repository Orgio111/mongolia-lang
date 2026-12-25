#![forbid(unsafe_code)]
//! Lightweight static contract verifier (`requires`/`ensures` / `шаардана`/`батална`)
//! and proven bounds-check elimination for Mongolia (`.mn`).

pub mod domain;
pub mod verifier;

pub use domain::Interval;
pub use verifier::{verify_program, VerifyReport, Violation};
