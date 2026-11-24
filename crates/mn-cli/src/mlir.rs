//! Verify the complete generated module before exposing it on stdout.
use mn_core::{
    engine::machine::Mir,
    frontend::{self, project::Sources},
};
use std::{
    env,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

pub(super) fn emit(
    mir: Mir,
    sources: &Sources,
    entry: &Path,
    lang: &str,
) -> Result<(), (u8, String)> {
    let module = mir
        .mlir(|span| {
            let location = frontend::Error {
                span,
                code: "E_MLIR",
                detail: String::new(),
            };
            if let Some((module, src, e)) = sources.locate(&location) {
                let path = if module.is_empty() {
                    entry
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned()
                } else {
                    module.replace("::", "/") + ".mn"
                };
                if let Some(prefix) = src.get(..e.span.start) {
                    return (
                        path,
                        1 + prefix.bytes().filter(|&b| b == b'\n').count(),
                        1 + prefix.rsplit('\n').next().unwrap_or("").chars().count(),
                    );
                }
            }
            ("<generated>".into(), 1, 1)
        })
        .map_err(|e| {
            let message = if let Some((module, src, local)) = sources.locate(&e) {
                format!(
                    "{}: {}",
                    if module.is_empty() {
                        entry.display().to_string()
                    } else {
                        module.replace("::", "/") + ".mn"
                    },
                    super::diagnostic(src, &local, lang)
                )
            } else {
                super::diagnostic("", &e, lang)
            };
            (1, message)
        })?;
    let tool = env::var_os("MN_MLIR_OPT").unwrap_or_else(|| "mlir-opt-19".into());
    let unavailable =
        |e: std::io::Error| (2, format!("mlir-opt 19.1.7 required (MN_MLIR_OPT): {e}"));
    let version = Command::new(&tool)
        .arg("--version")
        .output()
        .map_err(unavailable)?;
    if !version.status.success()
        || !String::from_utf8_lossy(&version.stdout)
            .lines()
            .any(|line| {
                line.split_whitespace()
                    .collect::<Vec<_>>()
                    .ends_with(&["LLVM", "version", "19.1.7"])
            })
    {
        return Err((2, "expected mlir-opt reporting LLVM version 19.1.7".into()));
    }
    let mut child = Command::new(tool)
        .arg("--verify-each")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .map_err(unavailable)?;
    let write = child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(module.as_bytes());
    let status = child.wait().map_err(unavailable)?;
    if !status.success() {
        return Err((1, format!("MLIR verification failed ({status})")));
    }
    write.map_err(unavailable)?;
    std::io::stdout()
        .write_all(module.as_bytes())
        .map_err(|e| (2, e.to_string()))
}
