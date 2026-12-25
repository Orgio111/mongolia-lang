#![forbid(unsafe_code)]
//! High-level `mn pkg` operations: init, add, remove, update, build, publish --local, verify.
use crate::lockfile::{hash_package_dir, LockedPackage, Lockfile};
use crate::manifest::{DepSpec, Manifest, PackageMeta};
use crate::registry::{self, RegistryEntry};
use crate::semver::{resolve_best, VersionReq};
use mn_core::{engine, frontend::project::Sources};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn pkg_init(dir: &Path, name: &str) -> Result<(), String> {
    std::fs::create_dir_all(dir.join("src"))
        .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let manifest_path = dir.join("mn.toml");
    if manifest_path.exists() {
        return Err(format!("{} already exists", manifest_path.display()));
    }
    let m = Manifest {
        package: Some(PackageMeta {
            name: name.to_owned(),
            version: "0.1.0".to_owned(),
            edition: "2026".to_owned(),
            entry: "src/main.mn".to_owned(),
        }),
        dependencies: BTreeMap::new(),
        workspace_members: Vec::new(),
    };
    m.save(&manifest_path)?;
    let main_path = dir.join("src/main.mn");
    if !main_path.exists() {
        std::fs::write(
            &main_path,
            format!("fn main() {{\n    print(\"Hello from {name}\");\n}}\n"),
        )
        .map_err(|e| format!("cannot write {}: {e}", main_path.display()))?;
    }
    Ok(())
}

pub fn pkg_add(dir: &Path, name: &str, spec: DepSpec) -> Result<(), String> {
    let mp = dir.join("mn.toml");
    let mut m = Manifest::load(&mp)?;
    m.dependencies.insert(name.to_owned(), spec);
    m.save(&mp)
}

pub fn pkg_remove(dir: &Path, name: &str) -> Result<bool, String> {
    let mp = dir.join("mn.toml");
    let mut m = Manifest::load(&mp)?;
    let removed = m.dependencies.remove(name).is_some();
    m.save(&mp)?;
    Ok(removed)
}

struct ResolvedDep {
    dir: PathBuf,
    version: String,
    source: String,
    pubkey: Option<String>,
    signature: Option<String>,
}

fn resolve_dep_dir(
    root: &Path,
    name: &str,
    spec: &DepSpec,
    default_registry: Option<&Path>,
) -> Result<ResolvedDep, String> {
    match spec {
        DepSpec::Path { path } => {
            let p = root.join(path);
            let dm = Manifest::load(&p.join("mn.toml"))?;
            let meta = dm
                .package
                .ok_or_else(|| format!("path dep '{name}' has no [package]"))?;
            Ok(ResolvedDep {
                dir: p,
                version: meta.version,
                source: format!("path:{path}"),
                pubkey: None,
                signature: None,
            })
        }
        DepSpec::Git { git, rev } => {
            let cache_dir = root.join(".mn-deps").join(name);
            if cache_dir.exists() {
                std::fs::remove_dir_all(&cache_dir)
                    .map_err(|e| format!("cannot clean git dep dir: {e}"))?;
            }
            std::fs::create_dir_all(root.join(".mn-deps"))
                .map_err(|e| format!("cannot create .mn-deps: {e}"))?;
            let status = Command::new("git")
                .args(["clone", "--quiet", git, &cache_dir.to_string_lossy()])
                .status()
                .map_err(|e| format!("git clone failed: {e}"))?;
            if !status.success() {
                return Err(format!("git clone '{git}' failed"));
            }
            if let Some(r) = rev {
                let co = Command::new("git")
                    .current_dir(&cache_dir)
                    .args(["checkout", "--quiet", r])
                    .status()
                    .map_err(|e| format!("git checkout failed: {e}"))?;
                if !co.success() {
                    return Err(format!("git checkout '{r}' failed"));
                }
            }
            let dm = Manifest::load(&cache_dir.join("mn.toml"))?;
            let meta = dm
                .package
                .ok_or_else(|| format!("git dep '{name}' has no [package]"))?;
            let src = match rev {
                Some(r) => format!("git:{git}#{r}"),
                None => format!("git:{git}"),
            };
            Ok(ResolvedDep {
                dir: cache_dir,
                version: meta.version,
                source: src,
                pubkey: None,
                signature: None,
            })
        }
        DepSpec::Registry { version, registry } => {
            let reg_path = registry
                .as_deref()
                .map(PathBuf::from)
                .or_else(|| default_registry.map(Path::to_path_buf))
                .ok_or_else(|| {
                    format!("registry dependency '{name}' requires --registry DIR or registry=...")
                })?;
            let req = VersionReq::parse(version)?;
            let avail = registry::list_versions(&reg_path, name)?;
            let chosen = resolve_best(name, &avail, &[req])?;
            let vstr = chosen.to_string();
            let base = registry::package_dir(&reg_path, name, &vstr);
            let meta = RegistryEntry::load(&base.join("meta.json"))?;
            Ok(ResolvedDep {
                dir: base.join("pkg"),
                version: vstr,
                source: format!("registry:{}", reg_path.display()),
                pubkey: meta.pubkey,
                signature: meta.signature,
            })
        }
    }
}

pub fn pkg_update(dir: &Path, registry: Option<&Path>) -> Result<Lockfile, String> {
    let m = Manifest::load(&dir.join("mn.toml"))?;
    let mut lock = Lockfile::default();
    let mut stack: Vec<(PathBuf, Manifest)> = vec![(dir.to_path_buf(), m)];
    while let Some((base, cur)) = stack.pop() {
        for (name, spec) in &cur.dependencies {
            if lock.packages.contains_key(name) {
                continue;
            }
            let dep = resolve_dep_dir(&base, name, spec, registry)?;
            let sha256 = hash_package_dir(&dep.dir)?;
            lock.packages.insert(
                name.clone(),
                LockedPackage {
                    name: name.clone(),
                    version: dep.version,
                    source: dep.source,
                    sha256,
                    pubkey: dep.pubkey,
                    signature: dep.signature,
                },
            );
            if let Ok(dm) = Manifest::load(&dep.dir.join("mn.toml")) {
                stack.push((dep.dir, dm));
            }
        }
    }
    lock.save(&dir.join("mn.lock"))?;
    Ok(lock)
}

pub fn pkg_verify(
    dir: &Path,
    registry: Option<&Path>,
    required_pubkey: Option<&str>,
) -> Result<usize, String> {
    let m = Manifest::load(&dir.join("mn.toml"))?;
    let lock = Lockfile::load(&dir.join("mn.lock"))?;
    let mut checked = 0usize;
    for (name, spec) in &m.dependencies {
        let locked = lock
            .packages
            .get(name)
            .ok_or_else(|| format!("dependency '{name}' missing from mn.lock"))?;
        let dep_dir = match spec {
            DepSpec::Path { path } => dir.join(path),
            DepSpec::Git { .. } => dir.join(".mn-deps").join(name),
            DepSpec::Registry { registry: reg, .. } => {
                let reg_path = reg
                    .as_deref()
                    .map(PathBuf::from)
                    .or_else(|| registry.map(Path::to_path_buf))
                    .ok_or_else(|| format!("registry path required to verify '{name}'"))?;
                let base = registry::package_dir(&reg_path, name, &locked.version);
                let meta = RegistryEntry::load(&base.join("meta.json"))?;
                registry::verify_entry(&meta, &base.join("pkg"), required_pubkey)?;
                checked += 1;
                continue;
            }
        };
        let actual = hash_package_dir(&dep_dir)?;
        if actual != locked.sha256 {
            return Err(format!(
                "lockfile SHA-256 mismatch for '{name}': expected {}, got {actual}",
                locked.sha256
            ));
        }
        checked += 1;
    }
    Ok(checked)
}

pub fn pkg_build(
    dir: &Path,
    registry: Option<&Path>,
    workspace: bool,
) -> Result<Vec<PathBuf>, String> {
    let m = Manifest::load(&dir.join("mn.toml"))?;
    if workspace || !m.workspace_members.is_empty() && m.package.is_none() {
        let mut built = Vec::new();
        for member in &m.workspace_members {
            let member_dir = dir.join(member);
            built.extend(pkg_build(&member_dir, registry, false)?);
        }
        return Ok(built);
    }
    let meta = m
        .package
        .ok_or_else(|| "no [package] in mn.toml".to_owned())?;
    if !m.dependencies.is_empty() {
        if !dir.join("mn.lock").exists() {
            pkg_update(dir, registry)?;
        }
        pkg_verify(dir, registry, None)?;
    }
    let entry_path = dir.join(&meta.entry);
    let src = std::fs::read_to_string(&entry_path)
        .map_err(|e| format!("cannot read entry {}: {e}", entry_path.display()))?;
    // Map imported dependency names to their resolved directories.
    let mut dep_dirs = BTreeMap::new();
    for (name, spec) in &m.dependencies {
        if let Ok(dep) = resolve_dep_dir(dir, name, spec, registry) {
            dep_dirs.insert(name.clone(), dep.dir);
        }
    }
    let mut sources = Sources::default();
    let program = sources
        .parse(src, |mod_path| {
            let rel = format!("{}.mn", mod_path.replace("::", "/"));
            let local = dir.join("src").join(&rel);
            if local.is_file() {
                return std::fs::read_to_string(&local).map_err(|e| e.to_string());
            }
            if let Some((dep, rest)) = mod_path.split_once("::") {
                if let Some(d) = dep_dirs.get(dep) {
                    let dp = d
                        .join("src")
                        .join(format!("{}.mn", rest.replace("::", "/")));
                    return std::fs::read_to_string(&dp).map_err(|e| e.to_string());
                }
            } else if let Some(d) = dep_dirs.get(mod_path) {
                let dp = d.join("src/lib.mn");
                return std::fs::read_to_string(&dp).map_err(|e| e.to_string());
            }
            Err(format!("module '{mod_path}' not found"))
        })
        .map_err(|e| format!("{}: {}", e.code, e.detail))?;
    let image = engine::validate(&program)
        .and_then(|v| v.mir()?.compile(true))
        .map_err(|e| format!("{}: {}", e.code, e.detail))?;
    let bytes = image
        .encode()
        .map_err(|e| format!("{}: {}", e.code, e.detail))?;
    let out_dir = dir.join("target/mn");
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("cannot create {}: {e}", out_dir.display()))?;
    let out_path = out_dir.join(format!("{}.mnbc", meta.name));
    std::fs::write(&out_path, bytes)
        .map_err(|e| format!("cannot write {}: {e}", out_path.display()))?;
    Ok(vec![out_path])
}

pub fn pkg_publish_local(
    dir: &Path,
    registry: &Path,
    seed_hex: Option<&str>,
) -> Result<RegistryEntry, String> {
    let m = Manifest::load(&dir.join("mn.toml"))?;
    let meta = m
        .package
        .ok_or_else(|| "cannot publish workspace root without [package]".to_owned())?;
    registry::publish(dir, registry, &meta.name, &meta.version, seed_hex)
}
