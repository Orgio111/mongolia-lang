use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, UNIX_EPOCH};

const LIMIT: usize = 1_000_000;
pub const MAX_CONCURRENT_REQUESTS: usize = 4;
const MAX_CACHED_SESSIONS: usize = 16;

struct RequestLimiter {
    active: Mutex<usize>,
    available: Condvar,
}

impl RequestLimiter {
    fn new() -> Self {
        Self {
            active: Mutex::new(0),
            available: Condvar::new(),
        }
    }

    fn acquire(&self) -> RequestPermit<'_> {
        let mut active = self
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while *active >= MAX_CONCURRENT_REQUESTS {
            active = self
                .available
                .wait(active)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        *active += 1;
        RequestPermit { limiter: self }
    }
}

struct RequestPermit<'a> {
    limiter: &'a RequestLimiter,
}

impl Drop for RequestPermit<'_> {
    fn drop(&mut self) {
        let mut active = self
            .limiter
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *active -= 1;
        self.limiter.available.notify_one();
    }
}

static REQUEST_LIMITER: OnceLock<RequestLimiter> = OnceLock::new();

fn request_limiter() -> &'static RequestLimiter {
    REQUEST_LIMITER.get_or_init(RequestLimiter::new)
}

unsafe extern "C" {
    fn mn_ov_devices(out: *mut c_char, cap: usize, error: *mut c_char) -> c_int;
    fn mn_ov_session_open(
        path: *const c_char,
        device: *const c_char,
        cache: *const c_char,
        dims: *const i64,
        rank: usize,
        session: *mut *mut c_void,
        error: *mut c_char,
    ) -> c_int;
    fn mn_ov_session_infer(
        session: *mut c_void,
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
        timeout_ms: u64,
        cancel: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
        cancel_context: *mut c_void,
    ) -> c_int;
    fn mn_ov_session_free(session: *mut c_void);
}

fn text(bytes: &[c_char]) -> String {
    let data: Vec<u8> = bytes.iter().map(|value| *value as u8).collect();
    CStr::from_bytes_until_nul(&data)
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "invalid SDK response".into())
}

#[derive(Clone, Debug, Default)]
pub struct CancellationToken(Arc<AtomicBool>);

impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

unsafe extern "C" fn cancellation_requested(context: *mut c_void) -> c_int {
    if context.is_null() {
        return 0;
    }
    // SAFETY: infer_with_options keeps the token alive while the native request runs.
    let cancelled = unsafe { (&*(context as *const AtomicBool)).load(Ordering::Acquire) };
    i32::from(cancelled)
}

#[derive(Debug)]
pub struct Tensor {
    pub shape: Vec<i64>,
    pub data: Vec<f32>,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct ModelFingerprint {
    size: u64,
    modified_nanos: u128,
}

fn model_fingerprint(path: &str) -> Option<ModelFingerprint> {
    let metadata = std::fs::metadata(path).ok()?;
    let modified = metadata.modified().ok()?;
    let modified_nanos = modified.duration_since(UNIX_EPOCH).ok()?.as_nanos();
    Some(ModelFingerprint {
        size: metadata.len(),
        modified_nanos,
    })
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct SessionKey {
    path: String,
    device: String,
    cache: String,
    shape: Vec<i64>,
    fingerprint: Option<ModelFingerprint>,
}

struct Session {
    raw: NonNull<c_void>,
    // The native session creates a fresh request per call. Serializing calls per
    // cached session keeps cache lifetime and request cleanup easy to audit.
    call: Mutex<()>,
}

// SAFETY: all access to the native session is serialized by `call`; the cache
// retains an Arc until no caller can use the native object.
unsafe impl Send for Session {}
unsafe impl Sync for Session {}

impl Session {
    fn open(path: &str, device: &str, cache: &str, shape: &[i64]) -> Result<Self, String> {
        let path = CString::new(path).map_err(|_| "embedded NUL in model path".to_string())?;
        let device = CString::new(device).map_err(|_| "embedded NUL in device".to_string())?;
        let cache = CString::new(cache).map_err(|_| "embedded NUL in cache path".to_string())?;
        let mut raw = std::ptr::null_mut();
        let mut error = [0; 256];
        // SAFETY: all C strings and shape data remain alive for this call; the
        // bridge copies shape data and returns an owned session pointer.
        let ok = unsafe {
            mn_ov_session_open(
                path.as_ptr(),
                device.as_ptr(),
                cache.as_ptr(),
                shape.as_ptr(),
                shape.len(),
                &mut raw,
                error.as_mut_ptr(),
            )
        };
        if ok == 0 {
            return Err(text(&error));
        }
        let raw =
            NonNull::new(raw).ok_or_else(|| "OpenVINO returned an empty session".to_string())?;
        Ok(Self {
            raw,
            call: Mutex::new(()),
        })
    }

    fn infer(
        &self,
        shape: &[i64],
        input: &[f32],
        timeout: Option<Duration>,
        cancellation: Option<&CancellationToken>,
    ) -> Result<Tensor, String> {
        if cancellation.is_some_and(CancellationToken::is_cancelled) {
            return Err("inference cancelled".into());
        }
        let _call = self
            .call
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if cancellation.is_some_and(CancellationToken::is_cancelled) {
            return Err("inference cancelled".into());
        }
        let timeout_ms = timeout
            .map(|value| u64::try_from(value.as_millis()).unwrap_or(u64::MAX).max(1))
            .unwrap_or(0);
        let (callback, context) = match cancellation {
            Some(token) => (
                Some(cancellation_requested as unsafe extern "C" fn(*mut c_void) -> c_int),
                Arc::as_ptr(&token.0) as *mut c_void,
            ),
            None => (None, std::ptr::null_mut()),
        };
        let mut output = vec![0.0; LIMIT];
        let mut output_shape = [0_i64; 8];
        let mut written = 0;
        let mut rank = 0;
        let mut error = [0; 256];
        // SAFETY: the call holds `_call`, and all input/output buffers and the
        // cancellation token remain alive until the blocking native call ends.
        let ok = unsafe {
            mn_ov_session_infer(
                self.raw.as_ptr(),
                shape.as_ptr(),
                shape.len(),
                input.as_ptr(),
                input.len(),
                output.as_mut_ptr(),
                output.len(),
                &mut written,
                output_shape.as_mut_ptr(),
                &mut rank,
                error.as_mut_ptr(),
                timeout_ms,
                callback,
                context,
            )
        };
        if ok == 0 {
            return Err(text(&error));
        }
        if rank > output_shape.len() || written > output.len() {
            return Err("invalid OpenVINO output metadata".into());
        }
        output.truncate(written);
        Ok(Tensor {
            shape: output_shape[..rank].to_vec(),
            data: output,
        })
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: the cache and all callers hold the last Arc only after native
        // inference has returned, so this is the unique final release.
        unsafe { mn_ov_session_free(self.raw.as_ptr()) };
    }
}

type SessionCache = HashMap<SessionKey, Arc<Session>>;
static SESSION_CACHE: OnceLock<Mutex<SessionCache>> = OnceLock::new();

fn session_cache() -> &'static Mutex<SessionCache> {
    SESSION_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn cached_session(
    path: &str,
    device: &str,
    cache: &str,
    shape: &[i64],
    cancellation: Option<&CancellationToken>,
) -> Result<Arc<Session>, String> {
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err("inference cancelled".into());
    }
    let key = SessionKey {
        path: path.to_string(),
        device: device.to_string(),
        cache: cache.to_string(),
        shape: shape.to_vec(),
        fingerprint: model_fingerprint(path),
    };
    let mut entries = session_cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(session) = entries.get(&key) {
        return Ok(Arc::clone(session));
    }
    // The cache mutex deliberately covers compilation. This prevents two
    // threads in one process from writing the same OpenVINO CACHE_DIR entry.
    let session = Arc::new(Session::open(path, device, cache, shape)?);
    if entries.len() >= MAX_CACHED_SESSIONS {
        // HashMap iteration is intentionally arbitrary; this is a bounded cache,
        // not an LRU policy. A future eviction policy must preserve session
        // lifetime and cache-directory identity guarantees.
        if let Some(evicted) = entries.keys().next().cloned() {
            entries.remove(&evicted);
        }
    }
    entries.insert(key, Arc::clone(&session));
    Ok(session)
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

pub fn infer(
    path: &str,
    device: &str,
    cache: &str,
    shape: &[i64],
    input: &[f32],
) -> Result<Tensor, String> {
    infer_with_options(path, device, cache, shape, input, None, None)
}

pub fn infer_with_options(
    path: &str,
    device: &str,
    cache: &str,
    shape: &[i64],
    input: &[f32],
    timeout: Option<Duration>,
    cancellation: Option<&CancellationToken>,
) -> Result<Tensor, String> {
    if shape.is_empty() || shape.len() > 8 {
        return Err("input rank must be 1..8".into());
    }
    let cells = shape.iter().try_fold(1usize, |count, &dimension| {
        count
            .checked_mul(usize::try_from(dimension).ok()?)
            .filter(|&value| value > 0 && value <= LIMIT)
    });
    if cells != Some(input.len()) {
        return Err("input shape or size outside limits".into());
    }
    if !path.ends_with(".onnx") && !path.ends_with(".xml") {
        return Err("expected .onnx or .xml model".into());
    }
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err("inference cancelled".into());
    }
    let found = devices()?;
    let device = if device == "auto" { "CPU" } else { device };
    if !found.iter().any(|available| available == device) {
        return Err(format!("unavailable device: {device}"));
    }
    let _permit = request_limiter().acquire();
    let session = cached_session(path, device, cache, shape, cancellation)?;
    session.infer(shape, input, timeout, cancellation)
}

pub fn submit(
    path: String,
    device: String,
    cache: String,
    input: Tensor,
) -> std::io::Result<std::thread::JoinHandle<Result<Tensor, String>>> {
    submit_with_options(path, device, cache, input, None, None)
}

pub fn submit_with_options(
    path: String,
    device: String,
    cache: String,
    input: Tensor,
    timeout: Option<Duration>,
    cancellation: Option<CancellationToken>,
) -> std::io::Result<std::thread::JoinHandle<Result<Tensor, String>>> {
    std::thread::Builder::new()
        .name("mn-openvino".into())
        .spawn(move || {
            infer_with_options(
                &path,
                &device,
                &cache,
                &input.shape,
                &input.data,
                timeout,
                cancellation.as_ref(),
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{mpsc, Arc};

    #[test]
    fn request_limit_blocks_after_bound() {
        let limiter = Arc::new(RequestLimiter::new());
        let mut permits = (0..MAX_CONCURRENT_REQUESTS)
            .map(|_| limiter.acquire())
            .collect::<Vec<_>>();
        let (sender, receiver) = mpsc::channel();
        let waiting = Arc::clone(&limiter);
        let thread = std::thread::spawn(move || {
            let _permit = waiting.acquire();
            sender.send(()).expect("test receiver remains alive");
        });

        assert!(receiver.recv_timeout(Duration::from_millis(50)).is_err());
        permits.pop();
        assert!(receiver.recv_timeout(Duration::from_secs(1)).is_ok());
        thread.join().expect("request waiter should finish");
    }

    #[test]
    fn cancellation_token_is_shared_between_threads() {
        let token = CancellationToken::new();
        let worker = token.clone();
        let thread = std::thread::spawn(move || {
            while !worker.is_cancelled() {
                std::thread::yield_now();
            }
        });
        token.cancel();
        thread.join().expect("cancellation worker should finish");
        assert!(token.is_cancelled());
    }

    #[test]
    fn session_key_includes_shape_and_cache_identity() {
        let first = SessionKey {
            path: "model.onnx".into(),
            device: "CPU".into(),
            cache: "cache-a".into(),
            shape: vec![1, 4],
            fingerprint: None,
        };
        let mut different_shape = first.clone();
        different_shape.shape = vec![2, 4];
        let mut different_cache = first.clone();
        different_cache.cache = "cache-b".into();
        assert_ne!(first, different_shape);
        assert_ne!(first, different_cache);
    }

    #[test]
    fn model_fingerprint_changes_when_file_changes() {
        let path =
            std::env::temp_dir().join(format!("mn-openvino-fingerprint-{}", std::process::id()));
        std::fs::write(&path, b"one").expect("create fingerprint fixture");
        let first = model_fingerprint(path.to_str().expect("temporary path is UTF-8"));
        std::fs::write(&path, b"two-two").expect("update fingerprint fixture");
        let second = model_fingerprint(path.to_str().expect("temporary path is UTF-8"));
        let _ = std::fs::remove_file(&path);
        assert_ne!(first, second);
    }
}
