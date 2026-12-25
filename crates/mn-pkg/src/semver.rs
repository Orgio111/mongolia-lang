#![forbid(unsafe_code)]
//! SemVer 2.0 version parsing, requirement matching, and deterministic solver.
use std::collections::BTreeMap;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Version {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
}

impl Version {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim().strip_prefix('v').unwrap_or(raw.trim());
        let mut parts = s.split('.');
        let major = parts
            .next()
            .ok_or_else(|| format!("invalid version '{raw}'"))?
            .parse::<u64>()
            .map_err(|_| format!("invalid major version in '{raw}'"))?;
        let minor = parts
            .next()
            .unwrap_or("0")
            .parse::<u64>()
            .map_err(|_| format!("invalid minor version in '{raw}'"))?;
        let patch_str = parts.next().unwrap_or("0");
        let patch = patch_str
            .split('-')
            .next()
            .unwrap_or("0")
            .parse::<u64>()
            .map_err(|_| format!("invalid patch version in '{raw}'"))?;
        if parts.next().is_some() {
            return Err(format!("too many version components in '{raw}'"));
        }
        Ok(Self {
            major,
            minor,
            patch,
        })
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VersionReq {
    Any,
    Exact(Version),
    Caret(Version),
    Tilde(Version),
    Gte(Version),
}

impl VersionReq {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        if s.is_empty() || s == "*" {
            return Ok(Self::Any);
        }
        if let Some(rest) = s.strip_prefix('^') {
            return Ok(Self::Caret(Version::parse(rest)?));
        }
        if let Some(rest) = s.strip_prefix('~') {
            return Ok(Self::Tilde(Version::parse(rest)?));
        }
        if let Some(rest) = s.strip_prefix(">=") {
            return Ok(Self::Gte(Version::parse(rest)?));
        }
        if let Some(rest) = s.strip_prefix('=') {
            return Ok(Self::Exact(Version::parse(rest)?));
        }
        // Bare version defaults to caret matching (Cargo-compatible).
        Ok(Self::Caret(Version::parse(s)?))
    }

    pub fn matches(&self, v: Version) -> bool {
        match *self {
            Self::Any => true,
            Self::Exact(t) => v == t,
            Self::Gte(t) => v >= t,
            Self::Tilde(t) => v >= t && v.major == t.major && v.minor == t.minor,
            Self::Caret(t) => {
                if v < t {
                    return false;
                }
                if t.major > 0 {
                    v.major == t.major
                } else if t.minor > 0 {
                    v.major == 0 && v.minor == t.minor
                } else {
                    v == t
                }
            }
        }
    }
}

impl fmt::Display for VersionReq {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Any => write!(f, "*"),
            Self::Exact(v) => write!(f, "={v}"),
            Self::Caret(v) => write!(f, "^{v}"),
            Self::Tilde(v) => write!(f, "~{v}"),
            Self::Gte(v) => write!(f, ">={v}"),
        }
    }
}

/// Select the highest available version satisfying all requirements for `name`.
pub fn resolve_best(
    name: &str,
    available: &[Version],
    reqs: &[VersionReq],
) -> Result<Version, String> {
    let mut best: Option<Version> = None;
    for &v in available {
        if reqs.iter().all(|r| r.matches(v)) && best.is_none_or(|b| v > b) {
            best = Some(v);
        }
    }
    best.ok_or_else(|| {
        let req_str: Vec<String> = reqs.iter().map(ToString::to_string).collect();
        format!(
            "no version of '{name}' satisfies requirements [{}] (available: {:?})",
            req_str.join(", "),
            available
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
        )
    })
}

/// Resolve a flat dependency constraint map deterministically.
pub fn resolve_all(
    index: &BTreeMap<String, Vec<Version>>,
    constraints: &BTreeMap<String, Vec<VersionReq>>,
) -> Result<BTreeMap<String, Version>, String> {
    let mut chosen = BTreeMap::new();
    for (name, reqs) in constraints {
        let avail = index
            .get(name)
            .ok_or_else(|| format!("package '{name}' not found in registry"))?;
        let ver = resolve_best(name, avail, reqs)?;
        chosen.insert(name.clone(), ver);
    }
    Ok(chosen)
}
