//! Cross-OS Platform Abstraction Layer (PAL) for Mongolia (`linux-x86_64`,
//! `linux-aarch64`, `windows-x86_64`, `macos-x86_64`, `macos-aarch64`, `wasm32`).
//!
//! Pure safe Rust: consolidates target ABI metadata, dynamic library naming,
//! executable suffixes, monotonic/wall clocks, CPU feature summaries, bounded
//! scoped thread fan-out, and `repr(C)` ABI layout assertions.

use std::mem::{align_of, size_of};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetOs {
    Linux,
    Windows,
    MacOs,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetArch {
    X86_64,
    Aarch64,
    Wasm32,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CallingConvention {
    SysV64,
    Win64,
    Aapcs64,
    AppleArm64,
    WasmBasicC,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlatformDescriptor {
    pub os: TargetOs,
    pub arch: TargetArch,
    pub abi: CallingConvention,
    pub pointer_width_bits: u8,
    pub endian_little: bool,
    pub page_size_bytes: usize,
    pub path_separator: char,
    pub supports_threads: bool,
}

/// Canonical `#[repr(C)]` slice descriptor shared across FFI targets.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AbiBufferView {
    pub ptr_addr: u64,
    pub len_elems: u64,
    pub stride_bytes: u64,
    pub dtype_tag: u32,
    pub flags: u32,
}

// Compile-time ABI layout guarantees for cross-OS FFI interoperability.
const _: () = {
    assert!(size_of::<i64>() == 8);
    assert!(align_of::<i64>() == 8);
    assert!(size_of::<f64>() == 8);
    assert!(align_of::<f64>() == 8);
    assert!(size_of::<u32>() == 4);
    assert!(align_of::<u32>() == 4);
    assert!(size_of::<AbiBufferView>() == 32);
    assert!(align_of::<AbiBufferView>() == 8);
};

impl PlatformDescriptor {
    /// Detect the descriptor for the compiled host target.
    pub fn host() -> Self {
        let os = if cfg!(target_os = "linux") {
            TargetOs::Linux
        } else if cfg!(target_os = "windows") {
            TargetOs::Windows
        } else if cfg!(target_os = "macos") {
            TargetOs::MacOs
        } else {
            TargetOs::Other
        };
        let arch = if cfg!(target_arch = "x86_64") {
            TargetArch::X86_64
        } else if cfg!(target_arch = "aarch64") {
            TargetArch::Aarch64
        } else if cfg!(target_arch = "wasm32") {
            TargetArch::Wasm32
        } else {
            TargetArch::Other
        };
        Self::for_target(os, arch)
    }

    /// Construct a descriptor for an explicit OS/architecture pair.
    pub fn for_target(os: TargetOs, arch: TargetArch) -> Self {
        let abi = match (os, arch) {
            (_, TargetArch::Wasm32) => CallingConvention::WasmBasicC,
            (TargetOs::Windows, TargetArch::X86_64) => CallingConvention::Win64,
            (TargetOs::MacOs, TargetArch::Aarch64) => CallingConvention::AppleArm64,
            (_, TargetArch::Aarch64) => CallingConvention::Aapcs64,
            _ => CallingConvention::SysV64,
        };
        let page_size_bytes = match (os, arch) {
            (TargetOs::MacOs, TargetArch::Aarch64) => 16_384,
            (_, TargetArch::Wasm32) => 65_536,
            _ => 4_096,
        };
        let pointer_width_bits = if arch == TargetArch::Wasm32 { 32 } else { 64 };
        let path_separator = if os == TargetOs::Windows { '\\' } else { '/' };
        let supports_threads = arch != TargetArch::Wasm32;
        Self {
            os,
            arch,
            abi,
            pointer_width_bits,
            endian_little: true,
            page_size_bytes,
            path_separator,
            supports_threads,
        }
    }

    /// Parse standard shorthand or LLVM target identifiers.
    pub fn from_triple(triple: &str) -> Option<Self> {
        match triple {
            "linux-x86_64" | "x86_64-linux" | "x86_64-unknown-linux-gnu" => {
                Some(Self::for_target(TargetOs::Linux, TargetArch::X86_64))
            }
            "linux-aarch64" | "aarch64-linux" | "aarch64-unknown-linux-gnu" => {
                Some(Self::for_target(TargetOs::Linux, TargetArch::Aarch64))
            }
            "windows-x86_64" | "x86_64-windows" | "x86_64-pc-windows-msvc" => {
                Some(Self::for_target(TargetOs::Windows, TargetArch::X86_64))
            }
            "macos-x86_64" | "x86_64-macos" | "x86_64-apple-darwin" => {
                Some(Self::for_target(TargetOs::MacOs, TargetArch::X86_64))
            }
            "macos-aarch64" | "aarch64-macos" | "aarch64-apple-darwin" => {
                Some(Self::for_target(TargetOs::MacOs, TargetArch::Aarch64))
            }
            "wasm32" | "wasm32-unknown-unknown" | "wasm32-wasip1" => {
                Some(Self::for_target(TargetOs::Other, TargetArch::Wasm32))
            }
            _ => None,
        }
    }

    pub fn triple(&self) -> &'static str {
        match (self.os, self.arch) {
            (TargetOs::Linux, TargetArch::X86_64) => "linux-x86_64",
            (TargetOs::Linux, TargetArch::Aarch64) => "linux-aarch64",
            (TargetOs::Windows, TargetArch::X86_64) => "windows-x86_64",
            (TargetOs::MacOs, TargetArch::X86_64) => "macos-x86_64",
            (TargetOs::MacOs, TargetArch::Aarch64) => "macos-aarch64",
            (_, TargetArch::Wasm32) => "wasm32",
            _ => "unknown",
        }
    }

    pub fn dylib_filename(&self, stem: &str) -> String {
        match (self.os, self.arch) {
            (_, TargetArch::Wasm32) => format!("{stem}.wasm"),
            (TargetOs::Windows, _) => format!("{stem}.dll"),
            (TargetOs::MacOs, _) => format!("lib{stem}.dylib"),
            _ => format!("lib{stem}.so"),
        }
    }

    pub fn executable_filename(&self, stem: &str) -> String {
        match (self.os, self.arch) {
            (_, TargetArch::Wasm32) => format!("{stem}.wasm"),
            (TargetOs::Windows, _) => format!("{stem}.exe"),
            _ => stem.to_owned(),
        }
    }

    pub fn object_extension(&self) -> &'static str {
        if self.os == TargetOs::Windows {
            "obj"
        } else {
            "o"
        }
    }

    pub fn normalize_path_separators(&self, path: &str) -> String {
        if self.path_separator == '\\' {
            path.replace('/', "\\")
        } else {
            path.replace('\\', "/")
        }
    }
}

/// Safe cross-OS logical CPU count (at least 1).
pub fn logical_cores() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Monotonic elapsed nanoseconds anchored at first call in this process.
pub fn monotonic_ns() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let base = START.get_or_init(Instant::now);
    let nanos = base.elapsed().as_nanos();
    nanos.min(u128::from(u64::MAX)) as u64
}

/// Unix epoch wall-clock milliseconds (0 if system clock predates epoch).
pub fn unix_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis().min(u128::from(u64::MAX)) as u64)
        .unwrap_or(0)
}

/// Architecture-neutral CPU SIMD summary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuFeatureSummary {
    pub avx2: bool,
    pub fma: bool,
    pub avx_vnni: bool,
    pub f16c: bool,
    pub neon: bool,
}

impl CpuFeatureSummary {
    pub fn from_host(features: &crate::hardware::CpuFeatures) -> Self {
        Self {
            avx2: features.avx2,
            fma: features.fma,
            avx_vnni: features.avx_vnni,
            f16c: features.f16c,
            neon: cfg!(target_arch = "aarch64"),
        }
    }
}

/// Run a bounded list of independent closures concurrently using scoped OS threads.
pub fn run_scoped_tasks<T, F>(tasks: Vec<F>) -> Result<Vec<T>, String>
where
    T: Send,
    F: FnOnce() -> T + Send,
{
    if tasks.len() <= 1 {
        return Ok(tasks.into_iter().map(|f| f()).collect());
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = tasks.into_iter().map(|f| scope.spawn(f)).collect();
        let mut results = Vec::with_capacity(handles.len());
        for handle in handles {
            let val = handle
                .join()
                .map_err(|_| "PAL scoped worker thread panicked".to_owned())?;
            results.push(val);
        }
        Ok(results)
    })
}

/// Canonical 5-OS qualification matrix triples plus WebAssembly.
pub const QUALIFICATION_TRIPLES: &[&str] = &[
    "linux-x86_64",
    "linux-aarch64",
    "windows-x86_64",
    "macos-x86_64",
    "macos-aarch64",
    "wasm32",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn covers_all_five_os_arch_targets_and_wasm() {
        for &triple in QUALIFICATION_TRIPLES {
            let d = PlatformDescriptor::from_triple(triple).expect("known triple");
            assert_eq!(d.triple(), triple);
            assert!(d.page_size_bytes >= 4_096);
            assert!(d.endian_little);
        }
        let win = PlatformDescriptor::from_triple("windows-x86_64").unwrap();
        assert_eq!(win.abi, CallingConvention::Win64);
        assert_eq!(win.dylib_filename("mnrt"), "mnrt.dll");
        assert_eq!(win.executable_filename("app"), "app.exe");
        assert_eq!(win.object_extension(), "obj");
        assert_eq!(win.normalize_path_separators("a/b/c.mn"), "a\\b\\c.mn");

        let mac_arm = PlatformDescriptor::from_triple("macos-aarch64").unwrap();
        assert_eq!(mac_arm.abi, CallingConvention::AppleArm64);
        assert_eq!(mac_arm.page_size_bytes, 16_384);
        assert_eq!(mac_arm.dylib_filename("mnrt"), "libmnrt.dylib");
        assert_eq!(mac_arm.executable_filename("app"), "app");

        let linux = PlatformDescriptor::from_triple("linux-x86_64").unwrap();
        assert_eq!(linux.abi, CallingConvention::SysV64);
        assert_eq!(linux.dylib_filename("mnrt"), "libmnrt.so");

        let arm_linux = PlatformDescriptor::from_triple("linux-aarch64").unwrap();
        assert_eq!(arm_linux.abi, CallingConvention::Aapcs64);

        let wasm = PlatformDescriptor::from_triple("wasm32").unwrap();
        assert_eq!(wasm.abi, CallingConvention::WasmBasicC);
        assert!(!wasm.supports_threads);
        assert_eq!(wasm.pointer_width_bits, 32);
    }

    #[test]
    fn host_clocks_and_scoped_workers_work() {
        assert!(logical_cores() >= 1);
        let t0 = monotonic_ns();
        let t1 = monotonic_ns();
        assert!(t1 >= t0);
        assert!(unix_epoch_ms() > 1_700_000_000_000);
        let host = PlatformDescriptor::host();
        assert_ne!(host.triple(), "unknown");
        let out = run_scoped_tasks(vec![
            Box::new(|| 10_i64 + 4_i64) as Box<dyn FnOnce() -> i64 + Send>,
            Box::new(|| 20_i64 + 8_i64),
        ])
        .unwrap();
        assert_eq!(out, vec![14, 28]);
    }
}
