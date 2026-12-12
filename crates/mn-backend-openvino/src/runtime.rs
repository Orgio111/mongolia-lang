use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, TryLockError};
use std::time::{Duration, Instant, UNIX_EPOCH};

const LIMIT: usize = 1_000_000;
const CONTROL_POLL_INTERVAL: Duration = Duration::from_millis(25);

#[derive(Clone, Copy, Debug)]
struct Deadline {
    started: Instant,
    timeout: Option<Duration>,
}

impl Deadline {
    fn new(timeout: Option<Duration>) -> Self {
        Self {
            started: Instant::now(),
            timeout,
        }
    }

    fn remaining(&self) -> Option<Duration> {
        self.timeout.map(|limit| {
            let elapsed = self.started.elapsed();
            if elapsed >= limit {
                Duration::ZERO
            } else {
                limit - elapsed
            }
        })
    }

    fn check(&self, cancellation: Option<&CancellationToken>) -> Result<(), String> {
        if cancellation.is_some_and(CancellationToken::is_cancelled) {
            return Err("inference cancelled".into());
        }
        if self
            .remaining()
            .is_some_and(|remaining| remaining.is_zero())
        {
            return Err("inference timed out".into());
        }
        Ok(())
    }

    fn poll_wait(&self) -> Duration {
        self.remaining()
            .map(|remaining| remaining.min(CONTROL_POLL_INTERVAL))
            .unwrap_or(CONTROL_POLL_INTERVAL)
    }

    fn native_timeout_ms(&self) -> Result<u64, String> {
        let Some(remaining) = self.remaining() else {
            return Ok(0);
        };
        if remaining.is_zero() {
            return Err("inference timed out".into());
        }
        Ok(u64::try_from(remaining.as_millis())
            .unwrap_or(u64::MAX)
            .max(1))
    }

    #[cfg(test)]
    fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }
}

fn lock_with_control<'a, T>(
    mutex: &'a Mutex<T>,
    deadline: &Deadline,
    cancellation: Option<&CancellationToken>,
) -> Result<MutexGuard<'a, T>, String> {
    loop {
        match mutex.try_lock() {
            Ok(guard) => return Ok(guard),
            Err(TryLockError::Poisoned(poisoned)) => return Ok(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => {
                deadline.check(cancellation)?;
                std::thread::sleep(deadline.poll_wait());
            }
        }
    }
}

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

    fn acquire(
        &self,
        deadline: &Deadline,
        cancellation: Option<&CancellationToken>,
    ) -> Result<RequestPermit<'_>, String> {
        let mut active = lock_with_control(&self.active, deadline, cancellation)?;
        loop {
            deadline.check(cancellation)?;
            if *active < MAX_CONCURRENT_REQUESTS {
                *active += 1;
                return Ok(RequestPermit { limiter: self });
            }

            let (guard, _) = self
                .available
                .wait_timeout(active, deadline.poll_wait())
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            active = guard;
        }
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
        deadline: &Deadline,
        cancellation: Option<&CancellationToken>,
    ) -> Result<Tensor, String> {
        deadline.check(cancellation)?;
        let _call = lock_with_control(&self.call, deadline, cancellation)?;
        deadline.check(cancellation)?;
        let timeout_ms = deadline.native_timeout_ms()?;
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
    deadline: &Deadline,
    cancellation: Option<&CancellationToken>,
) -> Result<Arc<Session>, String> {
    deadline.check(cancellation)?;
    let key = SessionKey {
        path: path.to_string(),
        device: device.to_string(),
        cache: cache.to_string(),
        shape: shape.to_vec(),
        fingerprint: model_fingerprint(path),
    };
    let mut entries = lock_with_control(session_cache(), deadline, cancellation)?;
    if let Some(session) = entries.get(&key) {
        return Ok(Arc::clone(session));
    }
    // The cache mutex deliberately covers compilation. This prevents two
    // threads in one process from writing the same OpenVINO CACHE_DIR entry.
    let session = Arc::new(Session::open(path, device, cache, shape)?);
    // OpenVINO compilation is not interruptible through this C API. If the
    // caller was cancelled or the deadline elapsed while compiling, discard
    // the newly opened session rather than publishing it to the cache.
    deadline.check(cancellation)?;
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

fn resolve_device(requested: &str, available: &[String]) -> Result<String, String> {
    let requested = if requested.eq_ignore_ascii_case("auto") {
        "CPU"
    } else {
        requested
    };
    if available.iter().any(|device| device == requested) {
        return Ok(requested.to_string());
    }
    if requested.eq_ignore_ascii_case("GPU") {
        if let Some(device) = available
            .iter()
            .find(|device| device.strip_prefix("GPU.").is_some())
        {
            return Ok(device.clone());
        }
    }
    Err(format!("unavailable device: {requested}"))
}

#[allow(clippy::too_many_arguments)]
fn infer_with_permit<'a>(
    _permit: RequestPermit<'a>,
    path: &str,
    device: &str,
    cache: &str,
    shape: &[i64],
    input: &[f32],
    deadline: &Deadline,
    cancellation: Option<&CancellationToken>,
) -> Result<Tensor, String> {
    deadline.check(cancellation)?;
    let found = devices()?;
    deadline.check(cancellation)?;
    let device = resolve_device(device, &found)?;
    let session = cached_session(path, &device, cache, shape, deadline, cancellation)?;
    session.infer(shape, input, deadline, cancellation)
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
    let deadline = Deadline::new(timeout);
    let permit = request_limiter().acquire(&deadline, cancellation)?;
    infer_with_permit(
        permit,
        path,
        device,
        cache,
        shape,
        input,
        &deadline,
        cancellation,
    )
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
    let deadline = Deadline::new(timeout);
    let permit = request_limiter()
        .acquire(&deadline, cancellation.as_ref())
        .map_err(|message| {
            let kind = match message.as_str() {
                "inference cancelled" => std::io::ErrorKind::Interrupted,
                "inference timed out" => std::io::ErrorKind::TimedOut,
                _ => std::io::ErrorKind::Other,
            };
            std::io::Error::new(kind, message)
        })?;
    std::thread::Builder::new()
        .name("mn-openvino".into())
        .spawn(move || {
            infer_with_permit(
                permit,
                &path,
                &device,
                &cache,
                &input.shape,
                &input.data,
                &deadline,
                cancellation.as_ref(),
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{mpsc, Arc};

    #[test]
    fn deadline_preserves_one_budget_across_wait_stages() {
        let deadline = Deadline::new(Some(Duration::from_millis(40)));
        std::thread::sleep(Duration::from_millis(10));
        let first = deadline.remaining().expect("bounded deadline");
        std::thread::sleep(Duration::from_millis(10));
        let second = deadline.remaining().expect("bounded deadline");
        assert!(second < first);
        assert!(deadline.elapsed() >= Duration::from_millis(20));
    }

    #[test]
    fn zero_deadline_expires_before_work() {
        let deadline = Deadline::new(Some(Duration::ZERO));
        assert_eq!(deadline.check(None), Err("inference timed out".into()));
        assert_eq!(
            deadline.native_timeout_ms(),
            Err("inference timed out".into())
        );
    }

    #[test]
    fn very_large_deadline_is_bounded_not_unlimited() {
        let deadline = Deadline::new(Some(Duration::MAX));
        assert!(deadline.check(None).is_ok());
        assert!(deadline.native_timeout_ms().is_ok());
    }

    #[test]
    fn native_timeout_uses_remaining_budget() {
        let deadline = Deadline::new(Some(Duration::from_millis(100)));
        let first = deadline.native_timeout_ms().expect("deadline is active");
        std::thread::sleep(Duration::from_millis(20));
        let second = deadline.native_timeout_ms().expect("deadline is active");
        assert!(second < first);
        assert!(second > 0);
    }

    #[test]
    fn lock_wait_honors_cancellation() {
        let mutex = Arc::new(Mutex::new(()));
        let guard = mutex.lock().expect("test lock should succeed");
        let token = CancellationToken::new();
        let worker_mutex = Arc::clone(&mutex);
        let worker_token = token.clone();
        let (sender, receiver) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            let deadline = Deadline::new(None);
            let result =
                lock_with_control(&worker_mutex, &deadline, Some(&worker_token)).map(|_| ());
            sender.send(result).expect("receiver remains alive");
        });
        std::thread::sleep(CONTROL_POLL_INTERVAL * 2);
        token.cancel();
        let result = receiver
            .recv_timeout(Duration::from_secs(1))
            .expect("cancelled lock waiter should finish");
        assert_eq!(
            result.expect_err("lock must be cancelled"),
            "inference cancelled"
        );
        drop(guard);
        thread.join().expect("lock waiter should not panic");
    }

    #[test]
    fn lock_wait_honors_timeout() {
        let mutex = Arc::new(Mutex::new(()));
        let guard = mutex.lock().expect("test lock should succeed");
        let worker_mutex = Arc::clone(&mutex);
        let (sender, receiver) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            let deadline = Deadline::new(Some(Duration::from_millis(10)));
            let result = lock_with_control(&worker_mutex, &deadline, None).map(|_| ());
            sender.send(result).expect("receiver remains alive");
        });
        let result = receiver
            .recv_timeout(Duration::from_secs(1))
            .expect("timed-out lock waiter should finish");
        assert_eq!(
            result.expect_err("lock must time out"),
            "inference timed out"
        );
        drop(guard);
        thread.join().expect("lock waiter should not panic");
    }

    #[test]
    fn request_limit_blocks_after_bound() {
        let limiter = Arc::new(RequestLimiter::new());
        let deadline = Deadline::new(None);
        let mut permits = (0..MAX_CONCURRENT_REQUESTS)
            .map(|_| {
                limiter
                    .acquire(&deadline, None)
                    .expect("permit should be available")
            })
            .collect::<Vec<_>>();
        let (sender, receiver) = mpsc::channel();
        let waiting = Arc::clone(&limiter);
        let thread = std::thread::spawn(move || {
            let deadline = Deadline::new(None);
            let _permit = waiting
                .acquire(&deadline, None)
                .expect("released permit should become available");
            sender.send(()).expect("test receiver remains alive");
        });

        assert!(receiver.recv_timeout(Duration::from_millis(50)).is_err());
        permits.pop();
        assert!(receiver.recv_timeout(Duration::from_secs(1)).is_ok());
        thread.join().expect("request waiter should finish");
    }

    #[test]
    fn request_limit_wait_honors_cancellation() {
        let limiter = Arc::new(RequestLimiter::new());
        let deadline = Deadline::new(None);
        let _permits = (0..MAX_CONCURRENT_REQUESTS)
            .map(|_| {
                limiter
                    .acquire(&deadline, None)
                    .expect("permit should be available")
            })
            .collect::<Vec<_>>();
        let token = CancellationToken::new();
        let worker_token = token.clone();
        let waiting = Arc::clone(&limiter);
        let (sender, receiver) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            let deadline = Deadline::new(None);
            let result = waiting.acquire(&deadline, Some(&worker_token)).map(|_| ());
            sender.send(result).expect("test receiver remains alive");
        });

        std::thread::sleep(Duration::from_millis(50));
        token.cancel();
        assert_eq!(
            receiver
                .recv_timeout(Duration::from_secs(1))
                .expect("cancelled waiter should finish")
                .expect_err("cancelled request must not acquire a permit"),
            "inference cancelled"
        );
        thread.join().expect("cancelled waiter should not panic");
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
    fn generic_gpu_alias_resolves_to_enumerated_gpu() {
        let available = vec!["CPU".into(), "GPU.0".into(), "GPU.1".into()];
        assert_eq!(resolve_device("GPU", &available), Ok("GPU.0".into()));
        assert_eq!(resolve_device("gpu", &available), Ok("GPU.0".into()));
        assert_eq!(resolve_device("GPU.1", &available), Ok("GPU.1".into()));
    }

    #[test]
    fn unavailable_device_is_rejected() {
        let available = vec!["CPU".into(), "GPU.0".into()];
        assert_eq!(
            resolve_device("NPU", &available),
            Err("unavailable device: NPU".into())
        );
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

    #[test]
    #[ignore = "requires a live OpenVINO model and SDK environment"]
    fn live_session_cache_load_failure_recovery_and_cancellation() {
        fn values(name: &str) -> Vec<f32> {
            std::env::var(name)
                .expect("live qualification input is required")
                .split(',')
                .map(|value| value.parse().expect("live input must be f32"))
                .collect()
        }

        fn shape(name: &str) -> Vec<i64> {
            std::env::var(name)
                .expect("live qualification shape is required")
                .split(',')
                .map(|value| value.parse().expect("live shape must be i64"))
                .collect()
        }

        let model = std::env::var("MN_OV_LIVE_MODEL").expect("MN_OV_LIVE_MODEL is required");
        let device = std::env::var("MN_OV_LIVE_DEVICE").unwrap_or_else(|_| "CPU".into());
        let dimensions = shape("MN_OV_LIVE_SHAPE");
        let input = values("MN_OV_LIVE_INPUT");
        let root = std::env::temp_dir().join(format!(
            "mn-openvino-live-{}-{}",
            std::process::id(),
            UNIX_EPOCH
                .elapsed()
                .expect("system clock is after UNIX_EPOCH")
                .as_nanos()
        ));
        let cache = root.join("cache");
        std::fs::create_dir_all(&cache).expect("create live cache");

        let first = infer_with_options(
            &model,
            &device,
            cache.to_str().expect("cache path is UTF-8"),
            &dimensions,
            &input,
            Some(Duration::from_secs(30)),
            None,
        )
        .expect("live CPU inference should succeed");
        assert_eq!(first.data.len(), input.len());

        let mut workers = Vec::new();
        for _ in 0..8 {
            let model = model.clone();
            let device = device.clone();
            let cache = cache.to_str().expect("cache path is UTF-8").to_owned();
            let dimensions = dimensions.clone();
            let input = input.clone();
            workers.push(std::thread::spawn(move || {
                infer_with_options(
                    &model,
                    &device,
                    &cache,
                    &dimensions,
                    &input,
                    Some(Duration::from_secs(30)),
                    None,
                )
            }));
        }
        for worker in workers {
            let result = worker.join().expect("live worker should not panic");
            assert!(
                result.is_ok(),
                "concurrent live inference failed: {result:?}"
            );
        }

        let recoverable = root.join("recoverable-cache");
        std::fs::write(&recoverable, b"not a directory").expect("create bad cache fixture");
        assert!(infer_with_options(
            &model,
            &device,
            recoverable.to_str().expect("cache path is UTF-8"),
            &dimensions,
            &input,
            Some(Duration::from_secs(30)),
            None,
        )
        .is_err());
        std::fs::remove_file(&recoverable).expect("remove bad cache fixture");
        std::fs::create_dir(&recoverable).expect("replace cache fixture with directory");
        assert!(infer_with_options(
            &model,
            &device,
            recoverable.to_str().expect("cache path is UTF-8"),
            &dimensions,
            &input,
            Some(Duration::from_secs(30)),
            None,
        )
        .is_ok());

        let cancel_model =
            std::env::var("MN_OV_LIVE_CANCEL_MODEL").expect("MN_OV_LIVE_CANCEL_MODEL is required");
        let cancel_dimensions = shape("MN_OV_LIVE_CANCEL_SHAPE");
        let cancel_input = values("MN_OV_LIVE_CANCEL_INPUT");
        let cancel_cache = root.join("cancel-cache");
        std::fs::create_dir_all(&cancel_cache).expect("create cancellation cache");
        let token = CancellationToken::new();
        let worker_token = token.clone();
        let handle = submit_with_options(
            cancel_model,
            device,
            cancel_cache.to_str().expect("cache path is UTF-8").into(),
            Tensor {
                shape: cancel_dimensions,
                data: cancel_input,
            },
            Some(Duration::from_secs(30)),
            Some(worker_token),
        )
        .expect("spawn live cancellation request");
        let delay = std::env::var("MN_OV_LIVE_CANCEL_AFTER_MS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(1);
        std::thread::sleep(Duration::from_millis(delay));
        token.cancel();
        let result = handle
            .join()
            .expect("live cancellation worker should not panic");
        assert!(
            matches!(&result, Err(message) if message == "inference cancelled"),
            "live cancellation result: {result:?}"
        );

        let _ = std::fs::remove_dir_all(root);
    }
}
