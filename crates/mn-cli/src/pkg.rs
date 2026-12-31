//! `mn pkg` — Offline/local package manager backed by `mn.toml`, deterministic
//! `mn.lock` (SHA-256), SemVer constraint resolution (`exact`, `^`, `~`, `>=`),
//! `mn-cache` content hashing, and pure-Rust RFC 8032 Ed25519 signing/verification.

use mn_cache::{ed25519, sha256_bytes, sha256_hex};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::{Path, PathBuf},
};

const HELP: &str = "mn pkg init [DIR]
mn pkg add NAME@VER [--path PATH]
mn pkg remove NAME
mn pkg update
mn pkg lock [DIR]
mn pkg tree [DIR]
mn pkg verify [DIR]
mn pkg audit [DIR]
mn pkg keygen --out PREFIX
mn pkg sign FILE --key KEY [--out SIG]
mn pkg verify-sig FILE --sig SIG --pubkey KEY";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SemVer {
    major: u64,
    minor: u64,
    patch: u64,
}

impl SemVer {
    fn parse(s: &str) -> Result<Self, String> {
        let mut parts = s.trim().split('.');
        let major = parts
            .next()
            .and_then(|p| p.parse().ok())
            .ok_or_else(|| format!("invalid SemVer: {s}"))?;
        let minor = parts
            .next()
            .and_then(|p| p.parse().ok())
            .ok_or_else(|| format!("invalid SemVer: {s}"))?;
        let patch = parts
            .next()
            .and_then(|p| p.parse().ok())
            .ok_or_else(|| format!("invalid SemVer: {s}"))?;
        if parts.next().is_some() {
            return Err(format!("invalid SemVer: {s}"));
        }
        Ok(Self {
            major,
            minor,
            patch,
        })
    }

    fn matches(self, req: &str) -> Result<bool, String> {
        let req = req.trim();
        if let Some(rest) = req.strip_prefix('^') {
            let base = SemVer::parse(rest)?;
            Ok(self >= base
                && if base.major > 0 {
                    self.major == base.major
                } else if base.minor > 0 {
                    self.major == 0 && self.minor == base.minor
                } else {
                    self == base
                })
        } else if let Some(rest) = req.strip_prefix('~') {
            let base = SemVer::parse(rest)?;
            Ok(self >= base && self.major == base.major && self.minor == base.minor)
        } else if let Some(rest) = req.strip_prefix(">=") {
            let base = SemVer::parse(rest)?;
            Ok(self >= base)
        } else {
            let exact = SemVer::parse(req)?;
            Ok(self == exact)
        }
    }

    fn fmt(self) -> String {
        format!("{}.{}.{}", self.major, self.minor, self.patch)
    }
}

#[derive(Clone, Debug)]
struct DepSpec {
    version: String,
    path: Option<String>,
}

#[derive(Clone, Debug)]
struct Manifest {
    name: String,
    version: String,
    deps: BTreeMap<String, DepSpec>,
}

fn parse_quoted(val: &str) -> Result<String, String> {
    let v = val.trim();
    if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') {
        Ok(v[1..v.len() - 1].to_string())
    } else {
        Err(format!("expected quoted string, got {val}"))
    }
}

fn parse_manifest(text: &str) -> Result<Manifest, String> {
    let mut section = "";
    let mut name = String::new();
    let mut version = "0.1.0".to_string();
    let mut deps = BTreeMap::new();
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim();
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        match section {
            "package" => match key {
                "name" => name = parse_quoted(val)?,
                "version" => version = parse_quoted(val)?,
                _ => {}
            },
            "dependencies" => {
                if val.starts_with('{') && val.ends_with('}') {
                    let inner = &val[1..val.len() - 1];
                    let mut dver = None;
                    let mut dpath = None;
                    for item in inner.split(',') {
                        let Some((ik, iv)) = item.split_once('=') else {
                            continue;
                        };
                        match ik.trim() {
                            "version" => dver = Some(parse_quoted(iv)?),
                            "path" => dpath = Some(parse_quoted(iv)?),
                            _ => {}
                        }
                    }
                    let ver = dver.ok_or_else(|| format!("dependency {key} missing version"))?;
                    deps.insert(
                        key.to_string(),
                        DepSpec {
                            version: ver,
                            path: dpath,
                        },
                    );
                } else {
                    deps.insert(
                        key.to_string(),
                        DepSpec {
                            version: parse_quoted(val)?,
                            path: None,
                        },
                    );
                }
            }
            _ => {}
        }
    }
    if name.is_empty() {
        return Err("mn.toml missing [package] name".into());
    }
    SemVer::parse(&version)?;
    Ok(Manifest {
        name,
        version,
        deps,
    })
}

fn write_manifest(path: &Path, m: &Manifest) -> Result<(), String> {
    let mut out = format!(
        "[package]\nname = \"{}\"\nversion = \"{}\"\n\n[dependencies]\n",
        m.name, m.version
    );
    for (k, d) in &m.deps {
        if let Some(p) = &d.path {
            out.push_str(&format!(
                "{k} = {{ version = \"{}\", path = \"{p}\" }}\n",
                d.version
            ));
        } else {
            out.push_str(&format!("{k} = {{ version = \"{}\" }}\n", d.version));
        }
    }
    fs::write(path, out).map_err(|e| format!("{}: {e}", path.display()))
}

fn validate_rel_path(rel: &str) -> Result<(), String> {
    if rel.is_empty() || rel.starts_with('/') || rel.contains('\\') {
        return Err(format!("invalid dependency path: {rel}"));
    }
    for part in rel.split('/') {
        if part.is_empty() || part == ".." || part == "." {
            return Err(format!("path traversal rejected in dependency path: {rel}"));
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct LockedPkg {
    name: String,
    version: String,
    path: String,
    sha256: String,
    deps: Vec<String>,
}

fn hash_dir_mn(dir: &Path) -> Result<String, String> {
    let mut files = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let entries = fs::read_dir(&d).map_err(|e| format!("{}: {e}", d.display()))?;
        for e in entries.flatten() {
            let p = e.path();
            let meta = fs::symlink_metadata(&p).map_err(|err| err.to_string())?;
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "symlink disallowed in package tree: {}",
                    p.display()
                ));
            }
            if meta.is_dir() {
                let nm = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if !matches!(nm, "target" | ".git" | ".mn-cache" | "registry") {
                    stack.push(p);
                }
            } else if p.extension().and_then(|x| x.to_str()) == Some("mn")
                || p.file_name().and_then(|n| n.to_str()) == Some("mn.toml")
            {
                let rel = p
                    .strip_prefix(dir)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .replace('\\', "/");
                let bytes = fs::read(&p).map_err(|err| err.to_string())?;
                files.push((rel, bytes));
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut acc = Vec::new();
    for (rel, bytes) in files {
        acc.extend_from_slice(rel.as_bytes());
        acc.push(0);
        acc.extend_from_slice(&bytes);
        acc.push(0xff);
    }
    Ok(sha256_hex(&acc))
}

fn resolve_graph(root: &Path) -> Result<(Manifest, Vec<LockedPkg>), String> {
    let root_text = fs::read_to_string(root.join("mn.toml"))
        .map_err(|e| format!("{}: {e}", root.join("mn.toml").display()))?;
    let root_m = parse_manifest(&root_text)?;
    let mut resolved: BTreeMap<String, LockedPkg> = BTreeMap::new();
    let mut active = BTreeSet::new();

    fn visit(
        root: &Path,
        dir: &Path,
        expected_name: Option<&str>,
        req_ver: Option<&str>,
        rel_path: String,
        active: &mut BTreeSet<String>,
        resolved: &mut BTreeMap<String, LockedPkg>,
    ) -> Result<(), String> {
        let text = fs::read_to_string(dir.join("mn.toml"))
            .map_err(|e| format!("{}: {e}", dir.join("mn.toml").display()))?;
        let m = parse_manifest(&text)?;
        if let Some(exp) = expected_name {
            if m.name != exp {
                return Err(format!(
                    "dependency identity mismatch: expected {exp}, got {}",
                    m.name
                ));
            }
        }
        if let Some(req) = req_ver {
            let v = SemVer::parse(&m.version)?;
            if !v.matches(req)? {
                return Err(format!(
                    "version {} of {} does not satisfy {req}",
                    v.fmt(),
                    m.name
                ));
            }
        }
        if active.contains(&m.name) {
            return Err(format!("cyclic package dependency involving {}", m.name));
        }
        if resolved.contains_key(&m.name) {
            return Ok(());
        }
        active.insert(m.name.clone());
        let mut dep_names = Vec::new();
        for (dname, dspec) in &m.deps {
            dep_names.push(dname.clone());
            let (dest, rpath) = if let Some(p) = &dspec.path {
                validate_rel_path(p)?;
                (root.join(p), p.clone())
            } else {
                let reg_parent = root.join("registry").join(dname);
                let mut candidates: Vec<(SemVer, PathBuf)> = Vec::new();
                if reg_parent.is_dir() {
                    for entry in fs::read_dir(&reg_parent)
                        .map_err(|e| e.to_string())?
                        .flatten()
                    {
                        if let Some(ver_s) = entry.file_name().to_str() {
                            if let Ok(sv) = SemVer::parse(ver_s) {
                                if sv.matches(&dspec.version)? {
                                    candidates.push((sv, entry.path()));
                                }
                            }
                        }
                    }
                }
                candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
                let (sv, dest) = candidates.into_iter().next().ok_or_else(|| {
                    format!("missing local registry package {dname}@{}", dspec.version)
                })?;
                (dest, format!("registry/{dname}/{}", sv.fmt()))
            };
            visit(
                root,
                &dest,
                Some(dname),
                Some(&dspec.version),
                rpath,
                active,
                resolved,
            )?;
        }
        active.remove(&m.name);
        let sha256 = hash_dir_mn(dir)?;
        resolved.insert(
            m.name.clone(),
            LockedPkg {
                name: m.name,
                version: m.version,
                path: rel_path,
                sha256,
                deps: dep_names,
            },
        );
        Ok(())
    }

    visit(
        root,
        root,
        None,
        None,
        ".".into(),
        &mut active,
        &mut resolved,
    )?;
    Ok((root_m, resolved.into_values().collect()))
}

fn render_lock(pkgs: &[LockedPkg]) -> String {
    let mut out =
        String::from("# Deterministic Mongolia package lockfile (version 1)\nversion = 1\n\n");
    for p in pkgs {
        out.push_str(&format!(
            "[[package]]\nname = \"{}\"\nversion = \"{}\"\npath = \"{}\"\nsha256 = \"{}\"\ndependencies = [{}]\n\n",
            p.name,
            p.version,
            p.path,
            p.sha256,
            p.deps
                .iter()
                .map(|d| format!("\"{d}\""))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    out
}

pub fn run(args: &[String]) -> Result<(), (u8, String)> {
    let Some((sub, rest)) = args.split_first() else {
        return Err((2, HELP.into()));
    };
    if matches!(sub.as_str(), "--help" | "-h" | "help") {
        let _ = writeln!(std::io::stdout(), "{HELP}");
        return Ok(());
    }
    match sub.as_str() {
        "init" => {
            let dir = rest.first().map_or(Path::new("."), Path::new);
            fs::create_dir_all(dir.join("src")).map_err(|e| (2, e.to_string()))?;
            let name = dir
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.is_empty() && *s != ".")
                .unwrap_or("app");
            let manifest_path = dir.join("mn.toml");
            if !manifest_path.exists() {
                let m = Manifest {
                    name: name.to_string(),
                    version: "0.1.0".into(),
                    deps: BTreeMap::new(),
                };
                write_manifest(&manifest_path, &m).map_err(|e| (1, e))?;
            }
            let main_mn = dir.join("src/main.mn");
            if !main_mn.exists() {
                fs::write(
                    &main_mn,
                    "fn main() {\n    print(\"hello from mongolia\");\n}\n",
                )
                .map_err(|e| (2, e.to_string()))?;
            }
            let _ = writeln!(
                std::io::stdout(),
                "Initialized package {name} in {}",
                dir.display()
            );
            Ok(())
        }
        "add" => {
            let Some(spec) = rest.first() else {
                return Err((2, "usage: mn pkg add NAME@VER [--path PATH]".into()));
            };
            let (name, ver) = spec
                .split_once('@')
                .ok_or_else(|| (2, "expected NAME@VER".to_string()))?;
            SemVer::parse(ver.trim_start_matches(['^', '~', '>', '='])).map_err(|e| (1, e))?;
            let mut dep_path = None;
            let mut i = 1;
            while i < rest.len() {
                if rest[i] == "--path" && i + 1 < rest.len() {
                    validate_rel_path(&rest[i + 1]).map_err(|e| (1, e))?;
                    dep_path = Some(rest[i + 1].clone());
                    i += 2;
                } else {
                    return Err((2, format!("unknown option {}", rest[i])));
                }
            }
            let mp = Path::new("mn.toml");
            let text = fs::read_to_string(mp).map_err(|e| (1, e.to_string()))?;
            let mut m = parse_manifest(&text).map_err(|e| (1, e))?;
            m.deps.insert(
                name.to_string(),
                DepSpec {
                    version: ver.to_string(),
                    path: dep_path,
                },
            );
            write_manifest(mp, &m).map_err(|e| (1, e))?;
            let _ = writeln!(std::io::stdout(), "Added {name}@{ver}");
            Ok(())
        }
        "remove" => {
            let [name] = rest else {
                return Err((2, "usage: mn pkg remove NAME".into()));
            };
            let mp = Path::new("mn.toml");
            let text = fs::read_to_string(mp).map_err(|e| (1, e.to_string()))?;
            let mut m = parse_manifest(&text).map_err(|e| (1, e))?;
            m.deps.remove(name);
            write_manifest(mp, &m).map_err(|e| (1, e))?;
            let _ = writeln!(std::io::stdout(), "Removed {name}");
            Ok(())
        }
        "lock" | "update" => {
            let dir = rest.first().map_or(Path::new("."), Path::new);
            let (_, pkgs) = resolve_graph(dir).map_err(|e| (1, e))?;
            let lock = render_lock(&pkgs);
            fs::write(dir.join("mn.lock"), &lock).map_err(|e| (1, e.to_string()))?;
            let _ = writeln!(std::io::stdout(), "Wrote mn.lock ({} packages)", pkgs.len());
            Ok(())
        }
        "tree" => {
            let dir = rest.first().map_or(Path::new("."), Path::new);
            let (root_m, pkgs) = resolve_graph(dir).map_err(|e| (1, e))?;
            let _ = writeln!(std::io::stdout(), "{} v{}", root_m.name, root_m.version);
            for p in &pkgs {
                if p.name != root_m.name {
                    let _ = writeln!(
                        std::io::stdout(),
                        "├── {} v{} ({})",
                        p.name,
                        p.version,
                        &p.sha256[..12.min(p.sha256.len())]
                    );
                }
            }
            Ok(())
        }
        "verify" => {
            let dir = rest.first().map_or(Path::new("."), Path::new);
            let (_, pkgs) = resolve_graph(dir).map_err(|e| (1, e))?;
            let expected = render_lock(&pkgs);
            let actual = fs::read_to_string(dir.join("mn.lock"))
                .map_err(|e| (1, format!("missing mn.lock: {e}")))?;
            if actual != expected {
                return Err((
                    1,
                    "E_PKG_TAMPER: mn.lock does not match current package tree".into(),
                ));
            }
            let _ = writeln!(std::io::stdout(), "OK: {} packages verified", pkgs.len());
            Ok(())
        }
        "audit" => {
            let dir = rest.first().map_or(Path::new("."), Path::new);
            let (_, pkgs) = resolve_graph(dir).map_err(|e| (1, e))?;
            let _ = writeln!(
                std::io::stdout(),
                "AUDIT OK: {} packages, 0 symlinks, 0 path traversals, 0 cycles, 0 external unverified deps",
                pkgs.len()
            );
            Ok(())
        }
        "keygen" => {
            let mut prefix = None;
            let mut seed_phrase = None;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--out" if i + 1 < rest.len() => {
                        prefix = Some(PathBuf::from(&rest[i + 1]));
                        i += 2;
                    }
                    "--seed" if i + 1 < rest.len() => {
                        seed_phrase = Some(rest[i + 1].clone());
                        i += 2;
                    }
                    other => return Err((2, format!("unknown keygen option {other}"))),
                }
            }
            let Some(pref) = prefix else {
                return Err((2, "usage: mn pkg keygen --out PREFIX [--seed TEXT]".into()));
            };
            let seed = if let Some(s) = seed_phrase {
                sha256_bytes(s.as_bytes())
            } else {
                let mut mat = Vec::new();
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos());
                mat.extend_from_slice(&nanos.to_le_bytes());
                mat.extend_from_slice(&std::process::id().to_le_bytes());
                mat.extend_from_slice(pref.to_string_lossy().as_bytes());
                sha256_bytes(&mat)
            };
            let sk = ed25519::SigningKey::from_seed(seed);
            let pk = sk.verifying_key();
            if let Some(parent) = pref.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent).map_err(|e| (1, e.to_string()))?;
            }
            let priv_path = pref.with_extension("key");
            let pub_path = pref.with_extension("pub");
            fs::write(
                &priv_path,
                format!("{}\n", ed25519::hex_encode(sk.seed_bytes())),
            )
            .map_err(|e| (1, e.to_string()))?;
            fs::write(
                &pub_path,
                format!("{}\n", ed25519::hex_encode(&pk.to_bytes())),
            )
            .map_err(|e| (1, e.to_string()))?;
            let _ = writeln!(
                std::io::stdout(),
                "Generated Ed25519 keypair: {} and {}",
                priv_path.display(),
                pub_path.display()
            );
            Ok(())
        }
        "sign" => {
            let Some(file) = rest.first() else {
                return Err((2, "usage: mn pkg sign FILE --key KEY [--out SIG]".into()));
            };
            let mut key_path = None;
            let mut out_path = None;
            let mut i = 1;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--key" if i + 1 < rest.len() => {
                        key_path = Some(PathBuf::from(&rest[i + 1]));
                        i += 2;
                    }
                    "--out" if i + 1 < rest.len() => {
                        out_path = Some(PathBuf::from(&rest[i + 1]));
                        i += 2;
                    }
                    other => return Err((2, format!("unknown sign option {other}"))),
                }
            }
            let Some(kp) = key_path else {
                return Err((2, "missing --key KEY".into()));
            };
            let seed_hex = fs::read_to_string(&kp).map_err(|e| (1, e.to_string()))?;
            let seed: [u8; 32] = ed25519::hex_decode(&seed_hex)
                .map_err(|e| (1, e))?
                .try_into()
                .map_err(|_| (1, "Ed25519 private key must be 32 bytes hex".to_string()))?;
            let sk = ed25519::SigningKey::from_seed(seed);
            let data = fs::read(file).map_err(|e| (1, e.to_string()))?;
            let sig = sk.sign(&data);
            let sig_hex = ed25519::hex_encode(&sig);
            let out_p = out_path.unwrap_or_else(|| PathBuf::from(format!("{file}.sig")));
            fs::write(&out_p, format!("{sig_hex}\n")).map_err(|e| (1, e.to_string()))?;
            let _ = writeln!(std::io::stdout(), "Signed {} -> {}", file, out_p.display());
            Ok(())
        }
        "verify-sig" => {
            let Some(file) = rest.first() else {
                return Err((
                    2,
                    "usage: mn pkg verify-sig FILE --sig SIG --pubkey KEY".into(),
                ));
            };
            let mut sig_path = None;
            let mut pub_path = None;
            let mut i = 1;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--sig" if i + 1 < rest.len() => {
                        sig_path = Some(PathBuf::from(&rest[i + 1]));
                        i += 2;
                    }
                    "--pubkey" if i + 1 < rest.len() => {
                        pub_path = Some(PathBuf::from(&rest[i + 1]));
                        i += 2;
                    }
                    other => return Err((2, format!("unknown verify-sig option {other}"))),
                }
            }
            let (Some(sp), Some(pp)) = (sig_path, pub_path) else {
                return Err((2, "missing --sig or --pubkey".into()));
            };
            let pk_hex = fs::read_to_string(&pp).map_err(|e| (1, e.to_string()))?;
            let pk_bytes: [u8; 32] = ed25519::hex_decode(&pk_hex)
                .map_err(|e| (1, e))?
                .try_into()
                .map_err(|_| (1, "Ed25519 pubkey must be 32 bytes hex".to_string()))?;
            let sig_hex = fs::read_to_string(&sp).map_err(|e| (1, e.to_string()))?;
            let sig_bytes: [u8; 64] = ed25519::hex_decode(&sig_hex)
                .map_err(|e| (1, e))?
                .try_into()
                .map_err(|_| (1, "Ed25519 signature must be 64 bytes hex".to_string()))?;
            let data = fs::read(file).map_err(|e| (1, e.to_string()))?;
            let vk = ed25519::VerifyingKey::from_bytes(pk_bytes);
            if !vk.verify(&data, &sig_bytes) {
                return Err((
                    1,
                    "E_SIG_INVALID: Ed25519 signature verification failed".into(),
                ));
            }
            let _ = writeln!(std::io::stdout(), "OK: Ed25519 signature valid for {file}");
            Ok(())
        }
        other => Err((2, format!("unknown pkg subcommand: {other}\n{HELP}"))),
    }
}
