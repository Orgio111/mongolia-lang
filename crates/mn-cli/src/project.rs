//! Local project reads. The caller controls the root; dependency paths come from parsed identifiers.
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};
pub(super) fn read(root: &Path, module: &str) -> Result<String, String> {
    let mut path = root.to_owned();
    let mut parts = module.split("::").peekable();
    while let Some(part) = parts.next() {
        let mut components = Path::new(part).components();
        if !matches!(components.next(), Some(std::path::Component::Normal(_)))
            || components.next().is_some()
        {
            return Err("invalid module path".into());
        }
        path.push(part);
        let last = parts.peek().is_none();
        if last {
            path.set_extension("mn");
        }
        let info = fs::symlink_metadata(&path).map_err(|err| format!("{module}: {err}"))?;
        if info.is_symlink() || (last && !info.is_file()) || (!last && !info.is_dir()) {
            return Err(format!("{module}: expected a regular project path"));
        }
    }
    let mut text = String::new();
    fs::File::open(path)
        .and_then(|f| {
            f.take(mn_core::frontend::MAX_SOURCE_BYTES as u64 + 1)
                .read_to_string(&mut text)
        })
        .map_err(|e| format!("{module}: {e}"))?;
    Ok(text)
}
pub(super) fn entry(path: &Path, command: &str) -> Result<PathBuf, (u8, String)> {
    if !path.is_dir() {
        return Ok(path.to_owned());
    }
    if !path.join("mn.toml").is_file() {
        return Err((2, "project directory requires mn.toml".into()));
    }
    for candidate in ["src/main.mn", "main.mn"] {
        let file = path.join(candidate);
        if file.is_file() {
            return Ok(file);
        }
    }
    let library = path.join("src/lib.mn");
    if command == "check" && library.is_file() {
        return Ok(library);
    }
    Err((
        2,
        "executable project requires src/main.mn or main.mn".into(),
    ))
}
pub(super) fn tests(project: &Path) -> Result<Vec<PathBuf>, (u8, String)> {
    if !project.join("mn.toml").is_file() {
        return Err((2, "test requires a project directory".into()));
    }
    let dir = project.join("tests");
    let io = |e: std::io::Error| (2, e.to_string());
    if !fs::symlink_metadata(&dir).map_err(io)?.is_dir() {
        return Err((2, "expected tests directory".into()));
    }
    let mut files = Vec::new();
    for item in fs::read_dir(dir).map_err(io)? {
        let item = item.map_err(io)?;
        if item.path().extension().is_some_and(|e| e == "mn") {
            if !item.file_type().map_err(io)?.is_file() {
                return Err((2, "test source must be a regular file".into()));
            }
            if files.len() >= 256 {
                return Err((2, "more than 256 tests".into()));
            }
            files.push(item.path());
        }
    }
    files.sort();
    if files.is_empty() {
        return Err((2, "no .mn test programs found".into()));
    }
    Ok(files)
}
