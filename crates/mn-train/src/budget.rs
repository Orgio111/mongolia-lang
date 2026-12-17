//! Host planning only: no model allocation, device-memory or throughput claims.
use crate::nano::{NanoConfig, VOCAB};
use std::fs;
use std::path::Path;

const MIB: u128 = 1 << 20;
const RESERVE: u128 = 64 * MIB; // dataset, checkpoint metadata, allocator and runtime slack

struct Estimate {
    parameters: u128,
    activations: u128,
    training: u128,
    serialization: u128,
}

impl Estimate {
    fn nano(cfg: NanoConfig, sequence: usize) -> Result<Self, String> {
        // Bound both dimensions before widening: even the quadratic terms and
        // all byte multipliers below fit in u128 for u32 dimensions.
        let dim = |n| {
            u32::try_from(n)
                .ok()
                .filter(|&v| v > 0)
                .map(u128::from)
                .ok_or("invalid nano dimension")
        };
        let e = dim(cfg.emb)?;
        let h = dim(cfg.hid)?;
        let p = VOCAB as u128 * (e + h + 1) + 3 * h * (e + h + 1);
        Self::new(p, e, h, sequence)
    }

    fn new(p: u128, e: u128, h: u128, sequence: usize) -> Result<Self, String> {
        if !(2..=crate::dataset::MAX_DOCUMENT_BYTES).contains(&sequence) {
            return Err(format!(
                "sequence must be in 2..={}",
                crate::dataset::MAX_DOCUMENT_BYTES
            ));
        }
        // Cache: embedding, five hidden vectors, logits. Double for scratch,
        // plus per-token Vec headers, allocation overhead and patch storage.
        let activations = sequence as u128 * (8 * (e + 5 * h + VOCAB as u128) + 512);
        // Master + two moments, gradients, flat/rounded weights and update scratch.
        let state = 12 * p;
        // Resume may retain the original MNMF while saving its replacement.
        let checkpoint = 24 * p; // f64 weights and both f64 moments
        let base = RESERVE + state + checkpoint;
        let training = base + 24 * p + activations;
        // f64 tensor records plus old and new Vec allocations during growth.
        let serialization = base + 4 * checkpoint;
        Ok(Self {
            parameters: p,
            activations,
            training,
            serialization,
        })
    }

    fn peak(&self) -> u128 {
        self.training.max(self.serialization)
    }

    fn check(&self, budget_mib: usize) -> Result<(), String> {
        if self.peak() > budget_mib as u128 * MIB {
            return Err(format!(
                "estimated peak {} MiB exceeds budget {budget_mib} MiB",
                self.peak().div_ceil(MIB)
            ));
        }
        Ok(())
    }
}

pub(crate) fn execute(args: &[String]) -> Result<String, String> {
    let (profile, flags) = args
        .split_first()
        .ok_or("estimate requires PROFILE [--sequence N] [--budget-mib N]")?;
    let mut sequence = None;
    let mut budget = None;
    for pair in flags.chunks(2) {
        let flag = pair[0].as_str();
        let slot = match flag {
            "--sequence" => &mut sequence,
            "--budget-mib" => &mut budget,
            _ => return Err(format!("unknown estimate option {flag}")),
        };
        if slot.is_some() {
            return Err(format!("duplicate {flag}"));
        }
        let n = pair
            .get(1)
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v != 0)
            .ok_or_else(|| format!("{flag} requires a positive integer"))?;
        *slot = Some(n);
    }
    let sequence = sequence.unwrap_or(1024);
    let (estimate, nominal) = match profile.as_str() {
        "tiny" => (Estimate::nano(NanoConfig::tiny(), sequence)?, false),
        "smoke" => (Estimate::nano(NanoConfig::smoke(), sequence)?, false),
        "nano" => (Estimate::nano(NanoConfig::nano(), sequence)?, false),
        name => {
            let millions: u128 = match name {
                "10m" => 10,
                "50m" => 50,
                "100m" => 100,
                "300m" => 300,
                "1b" => 1000,
                "3b" => 3000,
                "7b" => 7000,
                "14b" => 14000,
                _ => return Err(format!("unknown estimate profile {name}")),
            };
            // Nominal counts have no executable architecture. Use a single
            // recurrent layer width proxy (3*h*h) only for cache planning.
            let p = millions * 1_000_000;
            let h = (p as f64 / 3.0).sqrt().ceil() as u128;
            (Estimate::new(p, h, h, sequence)?, true)
        }
    };
    if let Some(limit) = budget {
        estimate.check(limit)?;
    }
    let budget = budget.map_or_else(|| "null".to_owned(), |n| n.to_string());
    // Profile is restricted to the literal names above; all other fields are numeric or boolean.
    Ok(format!(
        concat!(
            "{{\"profile\":\"{}\",\"estimate_only\":true,\"nominal_parameters\":{},",
            "\"parameters\":{},\"sequence\":{},\"budget_mib\":{},\"weights_bytes\":{},",
            "\"optimizer_bytes\":{},\"activation_bytes\":{},\"training_peak_bytes\":{},",
            "\"serialization_peak_bytes\":{},\"peak_bytes\":{},\"peak_mib\":{}}}"
        ),
        profile,
        nominal,
        estimate.parameters,
        sequence,
        budget,
        4 * estimate.parameters,
        8 * estimate.parameters,
        estimate.activations,
        estimate.training,
        estimate.serialization,
        estimate.peak(),
        estimate.peak().div_ceil(MIB)
    ))
}

fn mem_available(info: &str) -> Option<u128> {
    let mut fields = info
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?
        .split_whitespace();
    let kb = fields.next()?.parse::<u64>().ok()?;
    (fields.next()? == "kB").then_some(u128::from(kb) * 1024)
}

pub(crate) fn available() -> Result<u128, String> {
    let mut bytes = fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| mem_available(&s))
        .ok_or("cannot detect available host memory")?;
    // MemAvailable may describe the whole machine inside a container. Check
    // visible cgroup v2 ancestors, including the namespace root.
    let root = Path::new("/sys/fs/cgroup");
    let membership = fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let relative = membership
        .lines()
        .find_map(|s| s.strip_prefix("0::/"))
        .unwrap_or("");
    let mut dir = root.to_owned();
    for part in Path::new(relative).components() {
        if let std::path::Component::Normal(name) = part {
            dir.push(name);
        }
    }
    for path in dir.ancestors().take_while(|p| p.starts_with(root)) {
        let limit = match fs::read_to_string(path.join("memory.max")) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("cannot read memory.max: {e}")),
        };
        if limit.trim() == "max" {
            continue;
        }
        let max = limit
            .trim()
            .parse::<u64>()
            .map_err(|_| "invalid memory.max")?;
        let used = fs::read_to_string(path.join("memory.current"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .ok_or("cannot detect cgroup memory usage")?;
        bytes = bytes.min(u128::from(max.saturating_sub(used)));
    }
    Ok(bytes)
}

fn check_host(estimate: &Estimate, free: u128) -> Result<(), String> {
    let limit = (free / 4 * 3).min(isize::MAX as u128);
    if estimate.peak() > limit {
        return Err(format!(
            "estimated peak {} MiB exceeds safe available host memory {} MiB",
            estimate.peak().div_ceil(MIB),
            limit / MIB
        ));
    }
    Ok(())
}

/// Reserve headroom for the encoded file, decoded f64 model and f32 state.
pub(crate) fn read_nano(path: &str, budget_mib: usize) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut file = fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    let limit = (budget_mib as u128 * MIB).min(available()? / 4 * 3);
    if !meta.is_file() || u128::from(meta.len()) * 4 + RESERVE > limit {
        return Err("checkpoint requires a regular file within the host memory budget".into());
    }
    let n = usize::try_from(meta.len()).map_err(|_| "checkpoint length overflow")?;
    let mut data = Vec::new();
    data.try_reserve_exact(n)
        .map_err(|_| "checkpoint allocation failed")?;
    data.resize(n, 0);
    file.read_exact(&mut data).map_err(|e| e.to_string())?;
    if file.read(&mut [0]).map_err(|e| e.to_string())? != 0 {
        return Err("checkpoint length changed during read".into());
    }
    Ok(data)
}

/// Pass the longest document actually processed, not a requested truncation length.
pub(crate) fn admit(cfg: NanoConfig, sequence: usize, budget_mib: usize) -> Result<(), String> {
    let estimate = Estimate::nano(cfg, sequence)?;
    estimate.check(budget_mib)?;
    check_host(&estimate, available()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(s: &str) -> Result<String, String> {
        execute(&s.split_whitespace().map(String::from).collect::<Vec<_>>())
    }

    #[test]
    fn exact_profiles_match_layout() {
        for cfg in [NanoConfig::tiny(), NanoConfig::smoke()] {
            let state = crate::nano::NanoState::new(1, cfg).unwrap();
            assert_eq!(
                Estimate::nano(cfg, 32).unwrap().parameters,
                state.param_count() as u128
            );
        }
        for name in ["tiny", "smoke", "nano"] {
            assert!(run(name).unwrap().contains("\"nominal_parameters\":false"));
        }
    }

    #[test]
    fn nominal_profiles_are_only_estimates() {
        for name in ["10m", "50m", "100m", "300m", "1b", "3b", "7b", "14b"] {
            let json = run(name).unwrap();
            assert!(json.contains("\"estimate_only\":true,\"nominal_parameters\":true"));
            assert!(run(&format!("{name} --budget-mib 64")).is_err());
        }
        assert!(run("14b").unwrap().contains("\"parameters\":14000000000,"));
    }

    #[test]
    fn reject_invalid_requests() {
        for s in [
            "",
            "other",
            "tiny --sequence",
            "tiny --sequence 1",
            "nano --sequence 1048577",
            "tiny --budget-mib 0",
            "tiny --budget-mib -1",
            "tiny --sequence 2 --sequence 2",
            "tiny --other 4",
            "nano --sequence 9999999999999999999999999",
        ] {
            assert!(run(s).is_err(), "{s}");
        }
        for emb in [0, usize::MAX] {
            assert!(admit(
                NanoConfig {
                    emb,
                    hid: usize::MAX
                },
                2,
                1
            )
            .is_err());
        }
    }

    #[test]
    fn both_peaks_and_budget_rounding() {
        let short = Estimate::nano(NanoConfig::nano(), 2).unwrap();
        let long = Estimate::nano(NanoConfig::nano(), crate::dataset::MAX_DOCUMENT_BYTES).unwrap();
        assert!(short.serialization > short.training);
        assert!(long.training > long.serialization);
        let mib = short.peak().div_ceil(MIB) as usize;
        assert!(run(&format!("nano --budget-mib {mib} --sequence 2")).is_ok());
        assert!(admit(NanoConfig::nano(), 2, mib - 1)
            .unwrap_err()
            .contains("budget"));
        assert!(long.check(mib).is_err());
    }

    #[test]
    fn host_headroom_is_independent_of_requested_budget() {
        assert_eq!(
            mem_available("MemFree: 1 kB\nMemAvailable:  128 kB\n"),
            Some(131072)
        );
        assert_eq!(mem_available("MemAvailable: 128 MB"), None);
        let estimate = Estimate::nano(NanoConfig::tiny(), 2).unwrap();
        assert!(check_host(&estimate, estimate.peak()).is_err());
        assert!(check_host(&estimate, 2 * estimate.peak()).is_ok());
    }
}
