use std::ffi::{c_char, CStr, CString};
const LIMIT: usize = 1_000_000;
unsafe extern "C" {
    fn mn_ov_devices(out: *mut c_char, cap: usize, error: *mut c_char) -> i32;
    fn mn_ov_run(
        path: *const c_char,
        device: *const c_char,
        cache: *const c_char,
        dims: *const i64,
        rank: usize,
        input: *const f32,
        count: usize,
        output: *mut f32,
        capacity: usize,
        written: *mut usize,
        shape: *mut i64,
        out_rank: *mut usize,
        error: *mut c_char,
    ) -> i32;
}
fn text(bytes: &[c_char]) -> String {
    let data: Vec<u8> = bytes.iter().map(|v| *v as u8).collect();
    CStr::from_bytes_until_nul(&data)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "invalid SDK response".into())
}
pub fn devices() -> Result<Vec<String>, String> {
    let mut out = [0; 4096];
    let mut err = [0; 256];
    // SAFETY: bridge honors both writable buffer sizes and retains no pointer.
    if unsafe { mn_ov_devices(out.as_mut_ptr(), out.len(), err.as_mut_ptr()) } == 0 {
        return Err(text(&err));
    }
    Ok(text(&out).lines().map(String::from).collect())
}
#[derive(Debug)]
pub struct Tensor {
    pub shape: Vec<i64>,
    pub data: Vec<f32>,
}
pub fn infer(
    path: &str,
    device: &str,
    cache: &str,
    shape: &[i64],
    input: &[f32],
) -> Result<Tensor, String> {
    if shape.is_empty() || shape.len() > 8 {
        return Err("input rank must be 1..8".into());
    }
    let cells = shape.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(usize::try_from(d).ok()?)
            .filter(|&x| x > 0 && x <= LIMIT)
    });
    if cells != Some(input.len()) {
        return Err("input shape or size outside limits".into());
    }
    if !path.ends_with(".onnx") && !path.ends_with(".xml") {
        return Err("expected .onnx or .xml model".into());
    }
    let found = devices()?;
    let device = if device == "auto" { "CPU" } else { device };
    if !found.iter().any(|d| d == device) {
        return Err(format!("unavailable device: {device}"));
    }
    let string = |s: &str| CString::new(s).map_err(|_| "embedded NUL".to_string());
    let (path, device, cache) = (string(path)?, string(device)?, string(cache)?);
    let mut out = vec![0.; LIMIT];
    let mut dims = [0; 8];
    let mut written = 0;
    let mut rank = 0;
    let mut err = [0; 256];
    // SAFETY: inputs live through the blocking wait. All writable regions are
    // distinct; the bridge checks output extents before either copy.
    let ok = unsafe {
        mn_ov_run(
            path.as_ptr(),
            device.as_ptr(),
            cache.as_ptr(),
            shape.as_ptr(),
            shape.len(),
            input.as_ptr(),
            input.len(),
            out.as_mut_ptr(),
            out.len(),
            &mut written,
            dims.as_mut_ptr(),
            &mut rank,
            err.as_mut_ptr(),
        )
    };
    if ok == 0 {
        return Err(text(&err));
    }
    out.truncate(written);
    Ok(Tensor {
        shape: dims[..rank].to_vec(),
        data: out,
    })
}

/// Submit owned inputs to a background thread. Dropping the handle detaches
/// the caller; the request and its buffers remain owned until completion.
pub fn submit(
    path: String,
    device: String,
    cache: String,
    input: Tensor,
) -> std::io::Result<std::thread::JoinHandle<Result<Tensor, String>>> {
    std::thread::Builder::new()
        .name("mn-openvino".into())
        .spawn(move || infer(&path, &device, &cache, &input.shape, &input.data))
}
