#![forbid(unsafe_code)]
//! Deterministic `mn.toml` manifest parser and serializer (`[package]`, `[dependencies]`, `[workspace]`).
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageMeta {
    pub name: String,
    pub version: String,
    pub edition: String,
    pub entry: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DepSpec {
    Registry {
        version: String,
        registry: Option<String>,
    },
    Path {
        path: String,
    },
    Git {
        git: String,
        rev: Option<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Manifest {
    pub package: Option<PackageMeta>,
    pub dependencies: BTreeMap<String, DepSpec>,
    pub workspace_members: Vec<String>,
}

fn unquote(raw: &str) -> String {
    let s = raw.trim();
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        s[1..s.len() - 1].to_owned()
    } else {
        s.to_owned()
    }
}

fn parse_inline_table(raw: &str) -> Result<BTreeMap<String, String>, String> {
    let inner = raw
        .trim()
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| format!("malformed inline table: {raw}"))?;
    let mut map = BTreeMap::new();
    for pair in inner.split(',') {
        let p = pair.trim();
        if p.is_empty() {
            continue;
        }
        let (k, v) = p
            .split_once('=')
            .ok_or_else(|| format!("malformed inline entry: {p}"))?;
        map.insert(k.trim().to_owned(), unquote(v));
    }
    Ok(map)
}

fn parse_string_array(raw: &str) -> Result<Vec<String>, String> {
    let inner = raw
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| format!("malformed array: {raw}"))?;
    let mut out = Vec::new();
    for item in inner.split(',') {
        let t = item.trim();
        if !t.is_empty() {
            out.push(unquote(t));
        }
    }
    Ok(out)
}

impl Manifest {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        Self::parse(&text)
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        std::fs::write(path, self.render())
            .map_err(|e| format!("cannot write {}: {e}", path.display()))
    }

    pub fn parse(input: &str) -> Result<Self, String> {
        let mut section = String::new();
        let mut pkg_name = None;
        let mut pkg_ver = None;
        let mut pkg_edition = "2026".to_owned();
        let mut pkg_entry = "src/main.mn".to_owned();
        let mut dependencies = BTreeMap::new();
        let mut workspace_members = Vec::new();

        for (lineno, raw_line) in input.lines().enumerate() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].trim().to_owned();
                continue;
            }
            let (key, val) = line
                .split_once('=')
                .ok_or_else(|| format!("mn.toml:{}: expected key = value", lineno + 1))?;
            let key = unquote(key.trim());
            let val = val.trim();
            match section.as_str() {
                "package" => match key.as_str() {
                    "name" => pkg_name = Some(unquote(val)),
                    "version" => pkg_ver = Some(unquote(val)),
                    "edition" => pkg_edition = unquote(val),
                    "entry" => pkg_entry = unquote(val),
                    _ => {}
                },
                "dependencies" => {
                    let spec = if val.starts_with('{') {
                        let tbl = parse_inline_table(val)?;
                        if let Some(p) = tbl.get("path") {
                            DepSpec::Path { path: p.clone() }
                        } else if let Some(g) = tbl.get("git") {
                            DepSpec::Git {
                                git: g.clone(),
                                rev: tbl.get("rev").cloned(),
                            }
                        } else {
                            DepSpec::Registry {
                                version: tbl
                                    .get("version")
                                    .cloned()
                                    .unwrap_or_else(|| "*".to_owned()),
                                registry: tbl.get("registry").cloned(),
                            }
                        }
                    } else {
                        DepSpec::Registry {
                            version: unquote(val),
                            registry: None,
                        }
                    };
                    dependencies.insert(key, spec);
                }
                "workspace" if key == "members" => {
                    workspace_members = parse_string_array(val)?;
                }
                _ => {}
            }
        }

        let package = match (pkg_name, pkg_ver) {
            (Some(name), Some(version)) => Some(PackageMeta {
                name,
                version,
                edition: pkg_edition,
                entry: pkg_entry,
            }),
            (None, None) if !workspace_members.is_empty() => None,
            (Some(name), None) => Some(PackageMeta {
                name,
                version: "0.1.0".to_owned(),
                edition: pkg_edition,
                entry: pkg_entry,
            }),
            _ => {
                return Err("mn.toml missing [package] name/version or [workspace] members".into())
            }
        };

        Ok(Self {
            package,
            dependencies,
            workspace_members,
        })
    }

    pub fn render(&self) -> String {
        let mut out = String::new();
        if let Some(p) = &self.package {
            out.push_str("[package]\n");
            out.push_str(&format!("name = \"{}\"\n", p.name));
            out.push_str(&format!("version = \"{}\"\n", p.version));
            out.push_str(&format!("edition = \"{}\"\n", p.edition));
            out.push_str(&format!("entry = \"{}\"\n", p.entry));
        }
        if !self.workspace_members.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str("[workspace]\n");
            let items: Vec<String> = self
                .workspace_members
                .iter()
                .map(|m| format!("\"{m}\""))
                .collect();
            out.push_str(&format!("members = [{}]\n", items.join(", ")));
        }
        if !self.dependencies.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str("[dependencies]\n");
            for (k, spec) in &self.dependencies {
                match spec {
                    DepSpec::Registry {
                        version,
                        registry: None,
                    } => out.push_str(&format!("{k} = \"{version}\"\n")),
                    DepSpec::Registry {
                        version,
                        registry: Some(reg),
                    } => out.push_str(&format!(
                        "{k} = {{ version = \"{version}\", registry = \"{reg}\" }}\n"
                    )),
                    DepSpec::Path { path } => {
                        out.push_str(&format!("{k} = {{ path = \"{path}\" }}\n"))
                    }
                    DepSpec::Git { git, rev: None } => {
                        out.push_str(&format!("{k} = {{ git = \"{git}\" }}\n"))
                    }
                    DepSpec::Git {
                        git,
                        rev: Some(rev),
                    } => out.push_str(&format!("{k} = {{ git = \"{git}\", rev = \"{rev}\" }}\n")),
                }
            }
        }
        out
    }
}
