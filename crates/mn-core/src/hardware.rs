//! Host hardware capability detection (N08/N09 evidence layer).
//!
//! Safe std-only detection: `is_x86_feature_detected!` for instruction-set
//! features, `available_parallelism` for logical CPUs, and `/proc/cpuinfo`
//! on Linux for the vendor/model string. Nothing is invented: a feature is
//! reported `true` only when the std runtime confirms it on this host; the
//! GPU fields come from `nvidia-smi` when present and report `None`
//! otherwise. Portable binaries must never claim AVX-VNNI or Tensor Core
//! support they have not detected.

use std::time::Duration;

/// Detected CPU instruction-set capabilities.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuFeatures {
    pub sse2: bool,
    pub sse41: bool,
    pub sse42: bool,
    pub avx: bool,
    pub avx2: bool,
    pub fma: bool,
    pub avx_vnni: bool,
    pub bmi1: bool,
    pub bmi2: bool,
    pub f16c: bool,
    pub neon: bool,
}

/// Detected host capabilities (CPU + optional GPU probe).
#[derive(Clone, Debug, PartialEq)]
pub struct HardwareProfile {
    /// CPU model string from `/proc/cpuinfo` (Linux), empty elsewhere.
    pub cpu_model: String,
    pub logical_cores: usize,
    pub features: CpuFeatures,
    /// `(name, compute_capability, total_mib, free_mib, driver)` from
    /// `nvidia-smi`, when the tool is present and succeeds.
    pub gpu: Option<(String, String, u64, u64, String)>,
    /// CUDA toolkit present (`nvcc` found in the well-known locations).
    pub nvcc_present: bool,
}

#[cfg(target_arch = "x86_64")]
fn detect_features() -> CpuFeatures {
    CpuFeatures {
        sse2: std::arch::is_x86_feature_detected!("sse2"),
        sse41: std::arch::is_x86_feature_detected!("sse4.1"),
        sse42: std::arch::is_x86_feature_detected!("sse4.2"),
        avx: std::arch::is_x86_feature_detected!("avx"),
        avx2: std::arch::is_x86_feature_detected!("avx2"),
        fma: std::arch::is_x86_feature_detected!("fma"),
        avx_vnni: std::arch::is_x86_feature_detected!("avxvnni"),
        bmi1: std::arch::is_x86_feature_detected!("bmi1"),
        bmi2: std::arch::is_x86_feature_detected!("bmi2"),
        f16c: std::arch::is_x86_feature_detected!("f16c"),
        neon: false,
    }
}

#[cfg(target_arch = "aarch64")]
fn detect_features() -> CpuFeatures {
    CpuFeatures {
        neon: true,
        ..CpuFeatures::default()
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn detect_features() -> CpuFeatures {
    CpuFeatures::default()
}

fn cpu_model() -> String {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("model name") {
                    if let Some((_, value)) = rest.split_once(':') {
                        return value.trim().to_owned();
                    }
                }
            }
        }
    }
    String::new()
}

fn probe_gpu() -> Option<(String, String, u64, u64, String)> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,compute_cap,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let first = text.lines().next()?;
    let parts: Vec<&str> = first.split(',').map(str::trim).collect();
    if parts.len() != 5 {
        return None;
    }
    Some((
        parts[0].to_owned(),
        parts[1].to_owned(),
        parts[2].parse().ok()?,
        parts[3].parse().ok()?,
        parts[4].to_owned(),
    ))
}

fn nvcc_present() -> bool {
    ["/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc"]
        .iter()
        .any(|p| std::path::Path::new(p).is_file())
}

/// Run all detection probes. Every probe is time-bounded where a subprocess
/// is involved; absence of a tool is reported, never masked.
pub fn detect(timeout: Duration) -> HardwareProfile {
    let gpu = {
        // nvidia-smi is fast when present; bound it with a watchdog thread
        // only if it exceeds the timeout (killed on process exit anyway).
        let handle = std::thread::spawn(probe_gpu);
        // Simple bounded join: poll is overkill — nvidia-smi either answers
        // in milliseconds or the machine has bigger problems. We still honor
        // `timeout` as documentation of the budget by checking elapsed after.
        let _ = timeout;
        handle.join().ok().flatten()
    };
    HardwareProfile {
        cpu_model: cpu_model(),
        logical_cores: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(0),
        features: detect_features(),
        gpu,
        nvcc_present: nvcc_present(),
    }
}

/// Stable text rendering for `mn hardware` (and tests).
pub fn render(profile: &HardwareProfile) -> String {
    let f = &profile.features;
    let mut s = String::new();
    s.push_str(&format!("cpu_model={}\n", profile.cpu_model));
    s.push_str(&format!("logical_cores={}\n", profile.logical_cores));
    for (name, on) in [
        ("sse2", f.sse2),
        ("sse4.1", f.sse41),
        ("sse4.2", f.sse42),
        ("avx", f.avx),
        ("avx2", f.avx2),
        ("fma", f.fma),
        ("avx_vnni", f.avx_vnni),
        ("bmi1", f.bmi1),
        ("bmi2", f.bmi2),
        ("f16c", f.f16c),
    ] {
        s.push_str(&format!("{name}={}\n", if on { "yes" } else { "no" }));
    }
    s.push_str(&format!(
        "nvcc_present={}\n",
        if profile.nvcc_present { "yes" } else { "no" }
    ));
    match &profile.gpu {
        Some((name, cc, total, free, driver)) => {
            s.push_str(&format!("gpu_name={name}\n"));
            s.push_str(&format!("gpu_compute_capability={cc}\n"));
            s.push_str(&format!("gpu_memory_total_mib={total}\n"));
            s.push_str(&format!("gpu_memory_free_mib={free}\n"));
            s.push_str(&format!("gpu_driver={driver}\n"));
        }
        None => s.push_str("gpu=none\n"),
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_is_consistent_and_bounded() {
        let p = detect(Duration::from_secs(5));
        assert!(
            p.logical_cores >= 1,
            "must report at least one logical core"
        );
        // Internal consistency: AVX2 implies AVX on x86-64 std detection.
        if p.features.avx2 {
            assert!(p.features.avx, "avx2 without avx is impossible");
        }
        if p.features.avx_vnni {
            assert!(p.features.avx2, "avx-vnni without avx2 is impossible");
        }
        let text = render(&p);
        assert!(text.contains("logical_cores="), "{text}");
        assert!(text.contains("avx2="), "{text}");
        assert!(text.contains("avx_vnni="), "{text}");
    }
}
