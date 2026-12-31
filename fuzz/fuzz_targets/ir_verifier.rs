#![no_main]

use libfuzzer_sys::fuzz_target;
use mn_core::{
    engine::{validate, verifiers::verify_cfg_dominance, verify_all_passes},
    frontend,
};

fuzz_target!(|bytes: &[u8]| {
    if bytes.len() > 8192 {
        return;
    }
    if !bytes.is_empty() {
        let num_blocks = (bytes[0] as usize % 8) + 1;
        let entry_params = bytes.get(1).copied().unwrap_or(0) as usize % 4;
        let _ = verify_cfg_dominance(
            num_blocks,
            entry_params,
            |b| {
                let raw = bytes.get(2 + b).copied().unwrap_or(0) as usize;
                vec![raw % (num_blocks + 1)]
            },
            |b| bytes.get(10 + b).copied().unwrap_or(1) % 2 == 1,
            |b| vec![bytes.get(18 + b).copied().unwrap_or(0) as usize % 6],
            |b| vec![bytes.get(26 + b).copied().unwrap_or(0) as usize % 6],
        );
    }
    if let Ok(source) = std::str::from_utf8(bytes) {
        if let Ok(program) = frontend::parse(source) {
            if let Ok(checked) = validate(&program) {
                let _ = verify_all_passes(&checked);
            }
        }
    }
});
