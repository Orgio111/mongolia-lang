#![no_main]

use libfuzzer_sys::fuzz_target;
use mn_core::{engine, frontend};

fuzz_target!(|bytes: &[u8]| {
    if bytes.len() > 8192 {
        return;
    }
    if let Ok(source) = std::str::from_utf8(bytes) {
        if let Ok(program) = frontend::parse(source) {
            let _ = engine::check(&program);
        }
    }
});
