#![no_main]
use libfuzzer_sys::fuzz_target;
use mn_core::engine::machine::{Executable, Limits};
fuzz_target!(|data: &[u8]| {
    if let Ok(image) = Executable::decode(data) {
        assert_eq!(image.encode().unwrap(), data);
        let _ = image.execute(Limits {
            instructions: 128,
            live_values: 256,
            tensor_bytes: 8192,
        });
    }
});
