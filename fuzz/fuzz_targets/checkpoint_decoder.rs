#![no_main]

use libfuzzer_sys::fuzz_target;
use mn_core::{
    auth::{verify_and_decode_mnbc, verify_and_read_mnmf},
    model_format::read_model_bounded,
};

fuzz_target!(|bytes: &[u8]| {
    const MAX_BYTES: usize = 1024 * 1024;
    let key = b"fuzz-verification-key-32-bytes!!";
    let _ = read_model_bounded(bytes, &["transformer", "omni_peb"], MAX_BYTES);
    let _ = verify_and_decode_mnbc(bytes, key, None, MAX_BYTES, None);
    let _ = verify_and_read_mnmf(bytes, key, &["transformer", "omni_peb"], MAX_BYTES, None);
});
