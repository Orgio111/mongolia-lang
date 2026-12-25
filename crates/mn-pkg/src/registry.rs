#![forbid(unsafe_code)]
//! Offline/local filesystem registry supporting publish, SemVer listing, and Ed25519 verification.
use crate::lockfile::hash_package_dir;
use crate::semver::Version;
use mn_core::crypto::{ed25519_pubkey, ed25519_sign, ed25519_verify, hex_decode, hex_encode};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegistryEntry {
    pub name: String,
    pub version: String,
    pub sha256: String,
    pub pubkey: Option<String>,
    pub signature: Option<String>,
}

impl RegistryEntry {
    fn render(&self) -> String {
        let mut s = format!(
            "{{\n  \"name\": \"{}\",\n  \"version\": \"{}\",\n  \"sha256\": \"{}\"",
            self.name, self.version, self.sha256
        );
        if let Some(pk) = &self.pubkey {
            s.push_str(&format!(",\n  \"pubkey\": \"{pk}\""));
        }
        if let Some(sig) = &self.signature {
            s.push_str(&format!(",\n  \"signature\": \"{sig}\""));
        }
        s.push_str("\n}\n");
        s
    }

    pub fn load(meta_path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(meta_path)
            .map_err(|e| format!("cannot read {}: {e}", meta_path.display()))?;
        let mut map = BTreeMap::new();
        for line in text.lines() {
            let l = line.trim().trim_end_matches(',');
            if let Some((k, v)) = l.split_once(':') {
                let key = k.trim().trim_matches('"');
                let val = v.trim().trim_matches('"');
                map.insert(key.to_owned(), val.to_owned());
            }
        }
        Ok(Self {
            name: map
                .remove("name")
                .ok_or_else(|| "meta.json missing name".to_owned())?,
            version: map
                .remove("version")
                .ok_or_else(|| "meta.json missing version".to_owned())?,
            sha256: map
                .remove("sha256")
                .ok_or_else(|| "meta.json missing sha256".to_owned())?,
            pubkey: map.remove("pubkey"),
            signature: map.remove("signature"),
        })
    }
}

pub fn package_dir(registry: &Path, name: &str, version: &str) -> PathBuf {
    registry.join(name).join(version)
}

pub fn list_versions(registry: &Path, name: &str) -> Result<Vec<Version>, String> {
    let dir = registry.join(name);
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut versions = Vec::new();
    for entry in std::fs::read_dir(&dir)
        .map_err(|e| format!("cannot read registry dir {}: {e}", dir.display()))?
    {
        let entry = entry.map_err(|e| format!("registry read error: {e}"))?;
        if entry.path().is_dir() {
            if let Ok(v) = Version::parse(&entry.file_name().to_string_lossy()) {
                versions.push(v);
            }
        }
    }
    versions.sort();
    Ok(versions)
}

pub fn copy_package_sources(src: &Path, dst: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dst).map_err(|e| format!("cannot create {}: {e}", dst.display()))?;
    for entry in
        std::fs::read_dir(src).map_err(|e| format!("cannot read {}: {e}", src.display()))?
    {
        let entry = entry.map_err(|e| format!("dir read error: {e}"))?;
        let p = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name == "target" || name == "mn.lock" {
            continue;
        }
        let target = dst.join(&name);
        if p.is_dir() {
            copy_package_sources(&p, &target)?;
        } else if name == "mn.toml" || name.ends_with(".mn") {
            std::fs::copy(&p, &target).map_err(|e| format!("cannot copy {}: {e}", p.display()))?;
        }
    }
    Ok(())
}

pub fn signing_message(name: &str, version: &str, sha256: &str) -> Vec<u8> {
    format!("mn-pkg-v1:{name}@{version}:{sha256}").into_bytes()
}

pub fn publish(
    pkg_dir: &Path,
    registry: &Path,
    name: &str,
    version: &str,
    seed_hex: Option<&str>,
) -> Result<RegistryEntry, String> {
    let dest = package_dir(registry, name, version);
    let src_dst = dest.join("pkg");
    if src_dst.exists() {
        std::fs::remove_dir_all(&src_dst)
            .map_err(|e| format!("cannot replace existing package dir: {e}"))?;
    }
    copy_package_sources(pkg_dir, &src_dst)?;
    let sha256 = hash_package_dir(&src_dst)?;
    let (pubkey, signature) = if let Some(seed_raw) = seed_hex {
        let seed_bytes = hex_decode(seed_raw)?;
        let seed: [u8; 32] = seed_bytes
            .try_into()
            .map_err(|_| "Ed25519 signing seed must be 32 bytes (64 hex chars)".to_owned())?;
        let pk = ed25519_pubkey(&seed);
        let sig = ed25519_sign(&seed, &signing_message(name, version, &sha256));
        (Some(hex_encode(&pk)), Some(hex_encode(&sig)))
    } else {
        (None, None)
    };
    let entry = RegistryEntry {
        name: name.to_owned(),
        version: version.to_owned(),
        sha256,
        pubkey,
        signature,
    };
    std::fs::write(dest.join("meta.json"), entry.render())
        .map_err(|e| format!("cannot write meta.json: {e}"))?;
    Ok(entry)
}

pub fn verify_entry(
    entry: &RegistryEntry,
    pkg_path: &Path,
    required_pubkey: Option<&str>,
) -> Result<(), String> {
    let actual = hash_package_dir(pkg_path)?;
    if actual != entry.sha256 {
        return Err(format!(
            "SHA-256 mismatch for {}@{}: expected {}, got {}",
            entry.name, entry.version, entry.sha256, actual
        ));
    }
    if let Some(pk_hex) = required_pubkey.or(entry.pubkey.as_deref()) {
        let sig_hex = entry
            .signature
            .as_deref()
            .ok_or_else(|| format!("package {}@{} is unsigned", entry.name, entry.version))?;
        let pk: [u8; 32] = hex_decode(pk_hex)?
            .try_into()
            .map_err(|_| "Ed25519 public key must be 32 bytes".to_owned())?;
        let sig: [u8; 64] = hex_decode(sig_hex)?
            .try_into()
            .map_err(|_| "Ed25519 signature must be 64 bytes".to_owned())?;
        if !ed25519_verify(
            &pk,
            &signing_message(&entry.name, &entry.version, &entry.sha256),
            &sig,
        ) {
            return Err(format!(
                "invalid Ed25519 signature for {}@{}",
                entry.name, entry.version
            ));
        }
    }
    Ok(())
}
