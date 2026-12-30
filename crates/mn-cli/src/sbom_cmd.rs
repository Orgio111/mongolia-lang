//! `mn sbom` — Pure-Rust SPDX 2.3 verifier and CycloneDX 1.5 JSON exporter.

use mn_cache::sha256_hex;
use std::{fs, io::Write, path::PathBuf};

#[derive(Clone, Debug)]
struct LockPkg {
    name: String,
    version: String,
    checksum: Option<String>,
}

fn parse_cargo_lock(text: &str) -> Vec<LockPkg> {
    let mut pkgs = Vec::new();
    let mut in_pkg = false;
    let mut name = String::new();
    let mut version = String::new();
    let mut checksum = None;
    let flush =
        |pkgs: &mut Vec<LockPkg>, name: &mut String, ver: &mut String, ck: &mut Option<String>| {
            if !name.is_empty() && !ver.is_empty() {
                pkgs.push(LockPkg {
                    name: std::mem::take(name),
                    version: std::mem::take(ver),
                    checksum: ck.take(),
                });
            }
        };
    for raw in text.lines() {
        let line = raw.trim();
        if line == "[[package]]" {
            if in_pkg {
                flush(&mut pkgs, &mut name, &mut version, &mut checksum);
            }
            in_pkg = true;
            continue;
        }
        if !in_pkg {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let val = v.trim().trim_matches('"');
            match k.trim() {
                "name" => name = val.to_string(),
                "version" => version = val.to_string(),
                "checksum" => checksum = Some(val.to_string()),
                _ => {}
            }
        }
    }
    if in_pkg {
        flush(&mut pkgs, &mut name, &mut version, &mut checksum);
    }
    pkgs
}

fn build_spdx_json(lock_bytes: &[u8], pkgs: &[LockPkg]) -> String {
    let lock_hash = sha256_hex(lock_bytes);
    let mut sorted = pkgs.to_vec();
    sorted.sort_by(|a, b| a.name.cmp(&b.name).then(a.version.cmp(&b.version)));
    let entries: Vec<String> = sorted
        .iter()
        .map(|p| {
            let ck = match &p.checksum {
                Some(h) => format!(",\"checksums\":[{{\"algorithm\":\"SHA256\",\"checksumValue\":\"{h}\"}}]"),
                None => String::new(),
            };
            format!(
                "{{\"SPDXID\":\"SPDXRef-{}-{}\",\"name\":\"{}\",\"versionInfo\":\"{}\",\"filesAnalyzed\":false{ck}}}",
                p.name, p.version, p.name, p.version
            )
        })
        .collect();
    format!(
        "{{\"spdxVersion\":\"SPDX-2.3\",\"dataLicense\":\"CC0-1.0\",\"SPDXID\":\"SPDXRef-DOCUMENT\",\"name\":\"mn-cargo\",\"documentNamespace\":\"urn:mn:spdx:{lock_hash}\",\"packages\":[{}]}}\n",
        entries.join(",")
    )
}

fn build_cyclonedx_json(pkgs: &[LockPkg]) -> String {
    let mut sorted = pkgs.to_vec();
    sorted.sort_by(|a, b| a.name.cmp(&b.name).then(a.version.cmp(&b.version)));
    let comps: Vec<String> = sorted
        .iter()
        .map(|p| {
            let h = match &p.checksum {
                Some(c) => format!(",\"hashes\":[{{\"alg\":\"SHA-256\",\"content\":\"{c}\"}}]"),
                None => String::new(),
            };
            format!(
                "{{\"type\":\"library\",\"name\":\"{}\",\"version\":\"{}\",\"bom-ref\":\"{}@{}\"{h}}}",
                p.name, p.version, p.name, p.version
            )
        })
        .collect();
    format!(
        "{{\"bomFormat\":\"CycloneDX\",\"specVersion\":\"1.5\",\"version\":1,\"components\":[{}]}}\n",
        comps.join(",")
    )
}

pub fn run(args: &[String]) -> Result<(), (u8, String)> {
    let mut verify = false;
    let mut output: Option<PathBuf> = None;
    let mut cyclonedx: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                let _ = writeln!(
                    std::io::stdout(),
                    "mn sbom [--verify] [--output PATH] [--cyclonedx PATH]"
                );
                return Ok(());
            }
            "--verify" => {
                verify = true;
                i += 1;
            }
            "--output" | "-o" if i + 1 < args.len() => {
                output = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--cyclonedx" if i + 1 < args.len() => {
                cyclonedx = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            other => return Err((2, format!("unknown sbom option {other}"))),
        }
    }
    let lock_bytes = fs::read("Cargo.lock").map_err(|e| (1, format!("Cargo.lock: {e}")))?;
    let lock_text = std::str::from_utf8(&lock_bytes).map_err(|e| (1, e.to_string()))?;
    let pkgs = parse_cargo_lock(lock_text);
    let lock_hash = sha256_hex(&lock_bytes);

    if verify || (output.is_none() && cyclonedx.is_none()) {
        let sbom_text = fs::read_to_string("release/SBOM.spdx.json")
            .map_err(|e| (1, format!("release/SBOM.spdx.json: {e}")))?;
        let expected_ns = format!("urn:mn:spdx:{lock_hash}");
        if !sbom_text.contains(&expected_ns) {
            return Err((1, "SBOM namespace does not match Cargo.lock SHA-256".into()));
        }
        for p in &pkgs {
            let needle = format!("\"SPDXRef-{}-{}\"", p.name, p.version);
            if !sbom_text.contains(&needle) {
                return Err((1, format!("SBOM missing package {}@{}", p.name, p.version)));
            }
            if let Some(ref ck) = p.checksum {
                if !sbom_text.contains(ck) {
                    return Err((
                        1,
                        format!("SBOM digest mismatch for {}@{}", p.name, p.version),
                    ));
                }
            }
        }
        let _ = writeln!(
            std::io::stdout(),
            "SBOM OK: {} packages match Cargo.lock ({})",
            pkgs.len(),
            &lock_hash[..16]
        );
    }
    if let Some(out) = output {
        let json = build_spdx_json(&lock_bytes, &pkgs);
        fs::write(&out, json).map_err(|e| (1, e.to_string()))?;
        let _ = writeln!(std::io::stdout(), "Wrote SPDX SBOM to {}", out.display());
    }
    if let Some(cdx) = cyclonedx {
        let json = build_cyclonedx_json(&pkgs);
        fs::write(&cdx, json).map_err(|e| (1, e.to_string()))?;
        let _ = writeln!(
            std::io::stdout(),
            "Wrote CycloneDX SBOM to {}",
            cdx.display()
        );
    }
    Ok(())
}
