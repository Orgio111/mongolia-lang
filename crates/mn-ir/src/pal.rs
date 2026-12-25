//! Cross-Platform Platform Abstraction Layer (`PAL`) covering:
//! - `x86_64-unknown-linux-gnu`
//! - `aarch64-unknown-linux-gnu`
//! - `x86_64-pc-windows-msvc`
//! - `x86_64-apple-darwin`
//! - `aarch64-apple-darwin`
//!
//! Provides W^X anonymous memory (`mmap`/`mprotect`/`munmap`), dynamic library
//! loading (`dlopen`/`dlsym`/`dlclose`), monotonic timers, scoped threads,
//! path normalization, ABI layout checks, signal/trap descriptors, and SIMD dispatch.

use crate::llvm::TargetTriple;
use mn_core::hardware::{detect, CpuFeatures};
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AbiLayout {
    pub triple: TargetTriple,
    pub ptr_bytes: usize,
    pub usize_align: usize,
    pub i64_align: usize,
    pub f64_align: usize,
    pub c_int_bytes: usize,
    pub c_long_bytes: usize,
    pub red_zone_bytes: usize,
    pub stack_align_bytes: usize,
}

impl AbiLayout {
    pub const fn for_target(t: TargetTriple) -> Self {
        match t {
            TargetTriple::X86_64LinuxGnu | TargetTriple::X86_64AppleDarwin => Self {
                triple: t,
                ptr_bytes: 8,
                usize_align: 8,
                i64_align: 8,
                f64_align: 8,
                c_int_bytes: 4,
                c_long_bytes: 8,
                red_zone_bytes: 128,
                stack_align_bytes: 16,
            },
            TargetTriple::Aarch64LinuxGnu | TargetTriple::Aarch64AppleDarwin => Self {
                triple: t,
                ptr_bytes: 8,
                usize_align: 8,
                i64_align: 8,
                f64_align: 8,
                c_int_bytes: 4,
                c_long_bytes: 8,
                red_zone_bytes: 0,
                stack_align_bytes: 16,
            },
            TargetTriple::X86_64WindowsMsvc => Self {
                triple: t,
                ptr_bytes: 8,
                usize_align: 8,
                i64_align: 8,
                f64_align: 8,
                c_int_bytes: 4,
                c_long_bytes: 4, // LLP64 on Windows
                red_zone_bytes: 0,
                stack_align_bytes: 16,
            },
        }
    }
}

/// High-resolution monotonic timer.
pub struct MonotonicTimer(std::time::Instant);

impl MonotonicTimer {
    pub fn start() -> Self {
        Self(std::time::Instant::now())
    }
    pub fn elapsed_ns(&self) -> u128 {
        self.0.elapsed().as_nanos()
    }
    pub fn elapsed_ms(&self) -> f64 {
        self.0.elapsed().as_secs_f64() * 1000.0
    }
}

/// Normalize path separators deterministically to forward slashes for cross-platform IR/cache keys.
pub fn normalize_path(p: &Path) -> String {
    let raw = p.to_string_lossy();
    let norm = raw.replace('\\', "/");
    if let Some(stripped) = norm.strip_prefix("./") {
        stripped.to_owned()
    } else {
        norm
    }
}

pub fn temp_artifact_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(name)
}

/// Execute `N` scoped worker closures concurrently and collect results in order.
pub fn spawn_scoped<T: Send>(jobs: Vec<Box<dyn FnOnce() -> T + Send>>) -> Vec<T> {
    std::thread::scope(|s| {
        let handles: Vec<_> = jobs.into_iter().map(|job| s.spawn(job)).collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("PAL scoped thread panicked"))
            .collect()
    })
}

/// Runtime SIMD dispatch snapshot.
#[derive(Clone, Debug)]
pub struct SimdDispatch {
    pub target: TargetTriple,
    pub features: CpuFeatures,
    pub selected_isa: &'static str,
}

pub fn detect_simd_dispatch() -> SimdDispatch {
    let profile = detect(Duration::from_secs(2));
    let f = profile.features;
    let selected_isa = if f.avx_vnni && f.avx2 && f.fma {
        "avx2+fma+avx-vnni"
    } else if f.avx2 && f.fma {
        "avx2+fma"
    } else if f.avx2 {
        "avx2"
    } else if f.neon {
        "arm64-neon"
    } else {
        "scalar"
    };
    SimdDispatch {
        target: TargetTriple::host(),
        features: f,
        selected_isa,
    }
}

/// Signal / trap boundary contract description per target.
pub fn trap_mechanism(t: TargetTriple) -> &'static str {
    match t {
        TargetTriple::X86_64LinuxGnu | TargetTriple::Aarch64LinuxGnu => {
            "POSIX sigaction (SIGFPE/SIGILL/SIGSEGV)"
        }
        TargetTriple::X86_64AppleDarwin | TargetTriple::Aarch64AppleDarwin => {
            "Mach/POSIX sigaction (SIGTRAP/SIGILL)"
        }
        TargetTriple::X86_64WindowsMsvc => "Win32 Structured Exception Handling (SEH)",
    }
}

// ---------------------------------------------------------------------------
// Unix W^X anonymous memory & dynamic loader (audited unsafe boundary)
// ---------------------------------------------------------------------------

#[cfg(unix)]
mod unix_sys {
    use std::ffi::{c_char, c_int, c_void};

    pub const PROT_READ: c_int = 0x1;
    pub const PROT_WRITE: c_int = 0x2;
    pub const PROT_EXEC: c_int = 0x4;
    pub const MAP_PRIVATE: c_int = 0x02;
    #[cfg(target_os = "linux")]
    pub const MAP_ANON: c_int = 0x20;
    #[cfg(not(target_os = "linux"))]
    pub const MAP_ANON: c_int = 0x1000;
    pub const MAP_FAILED: *mut c_void = (!0usize) as *mut c_void;
    pub const RTLD_NOW: c_int = 2;

    extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: isize,
        ) -> *mut c_void;
        pub fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
        pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlclose(handle: *mut c_void) -> c_int;
        pub fn dlerror() -> *const c_char;
    }
}

/// W^X executable memory page (`RW` during write, `RX` during execution, `munmap` on drop).
#[cfg(unix)]
pub struct WwxBuffer {
    ptr: *mut std::ffi::c_void,
    len: usize,
    executable: bool,
}

#[cfg(unix)]
impl WwxBuffer {
    pub fn from_code(code: &[u8]) -> Result<Self, String> {
        if code.is_empty() {
            return Err("empty JIT code buffer".into());
        }
        let page = 4096usize;
        let len = code
            .len()
            .checked_add(page - 1)
            .ok_or("JIT buffer size overflow")?
            & !(page - 1);
        // SAFETY: anonymous private RW mapping; checked against MAP_FAILED.
        let ptr = unsafe {
            unix_sys::mmap(
                ptr::null_mut(),
                len,
                unix_sys::PROT_READ | unix_sys::PROT_WRITE,
                unix_sys::MAP_PRIVATE | unix_sys::MAP_ANON,
                -1,
                0,
            )
        };
        if ptr.is_null() || ptr == unix_sys::MAP_FAILED {
            return Err("mmap RW allocation failed".into());
        }
        // SAFETY: ptr is valid for `len >= code.len()` writable bytes.
        unsafe {
            ptr::copy_nonoverlapping(code.as_ptr(), ptr as *mut u8, code.len());
        }
        // SAFETY: transition strictly from RW to RX (W^X).
        let rc = unsafe { unix_sys::mprotect(ptr, len, unix_sys::PROT_READ | unix_sys::PROT_EXEC) };
        if rc != 0 {
            unsafe {
                unix_sys::munmap(ptr, len);
            }
            return Err("mprotect RX transition failed".into());
        }
        Ok(Self {
            ptr,
            len,
            executable: true,
        })
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr as *const u8
    }

    pub fn is_executable(&self) -> bool {
        self.executable
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[cfg(unix)]
impl Drop for WwxBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            // SAFETY: owns mapping created by `mmap`.
            unsafe {
                unix_sys::munmap(self.ptr, self.len);
            }
        }
    }
}

/// Safe wrapper over platform dynamic library loading (`dlopen`/`dlsym`/`dlclose`).
#[cfg(unix)]
pub struct DynLib {
    handle: *mut std::ffi::c_void,
}

#[cfg(unix)]
impl DynLib {
    pub fn open(path: &str) -> Result<Self, String> {
        let c_path = CString::new(path).map_err(|_| "NUL in library path".to_owned())?;
        // SAFETY: valid NUL-terminated path passed to dlopen.
        let handle = unsafe { unix_sys::dlopen(c_path.as_ptr(), unix_sys::RTLD_NOW) };
        if handle.is_null() {
            let msg = unsafe {
                let e = unix_sys::dlerror();
                if e.is_null() {
                    "dlopen failed".to_owned()
                } else {
                    CStr::from_ptr(e).to_string_lossy().into_owned()
                }
            };
            return Err(msg);
        }
        Ok(Self { handle })
    }

    pub fn symbol(&self, name: &str) -> Result<*mut std::ffi::c_void, String> {
        let c_name = CString::new(name).map_err(|_| "NUL in symbol name".to_owned())?;
        // SAFETY: handle is open and c_name is NUL-terminated.
        let sym = unsafe { unix_sys::dlsym(self.handle, c_name.as_ptr()) };
        if sym.is_null() {
            return Err(format!("symbol `{name}` not found"));
        }
        Ok(sym)
    }
}

#[cfg(unix)]
impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle owned by this DynLib.
            unsafe {
                unix_sys::dlclose(self.handle);
            }
        }
    }
}
