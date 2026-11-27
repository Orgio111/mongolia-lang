#![forbid(unsafe_code)]
use mn_core::{engine, frontend};
use std::{
    env,
    ffi::OsString,
    fs,
    io::{Read, Write},
    path::Path,
    process::ExitCode,
};

// Keep one displayed character per source scalar in a diagnostic excerpt.
fn display_text(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '\t' => ' ',
            '\u{2028}'
            | '\u{2029}'
            | '\u{061c}'
            | '\u{200e}'
            | '\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2066}'..='\u{2069}' => '�',
            c if c.is_control() => '�',
            c => c,
        })
        .collect()
}

fn diagnostic(source: &str, error: &frontend::Error, lang: &str) -> String {
    let start = error.span.start.min(source.len());
    let start = (0..=start)
        .rev()
        .find(|&i| source.is_char_boundary(i))
        .unwrap_or(0);
    let prefix = &source[..start];
    let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
    let column = prefix.rsplit('\n').next().unwrap_or("").chars().count() + 1;
    let row = source[start..].split('\n').next().unwrap_or("");
    let begin = prefix.rsplit('\n').next().unwrap_or("");
    let title = if lang == "mn" { "Алдаа" } else { "Error" };
    let explanation = if lang == "mn" {
        "Эх кодыг шалгана уу"
    } else {
        "Check the source expression"
    };
    let width = source
        .get(start..error.span.end.min(source.len()))
        .unwrap_or("")
        .chars()
        .take_while(|c| *c != '\n')
        .count()
        .clamp(1, 80);
    // Keep the real source column in the heading, but bound display work
    // and caret indentation for long physical lines.
    let begin_start = if column > 161 {
        begin.char_indices().rev().nth(79).map_or(0, |(i, _)| i)
    } else {
        0
    };
    let left = if begin_start > 0 { "…" } else { "" };
    let begin = &begin[begin_start..];
    let end = row.char_indices().nth(160).map_or(row.len(), |(i, _)| i);
    let right = if end < row.len() { "…" } else { "" };
    let detail = mn_core::diagnostics::render_detail(error, lang);
    let detail_end = detail
        .char_indices()
        .nth(256)
        .map_or(detail.len(), |(i, _)| i);
    let detail_suffix = if detail_end < detail.len() { "…" } else { "" };
    format!(
        "{title}[{}] {line}:{column}: {}{detail_suffix}\n{left}{}{}{right}\n{}{}\n{explanation}",
        error.code,
        display_text(&detail[..detail_end]),
        display_text(begin),
        display_text(&row[..end]),
        " ".repeat(begin.chars().count() + left.chars().count()),
        "^".repeat(width)
    )
}
#[cfg(feature = "mlir")]
mod mlir;
#[cfg(all(
    feature = "mlir",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
mod native;
mod project;
mod scaffold;

fn execute(args: Vec<OsString>) -> Result<(), (u8, String)> {
    execute_with_root(args, None)
}
fn execute_with_root(args: Vec<OsString>, root: Option<&Path>) -> Result<(), (u8, String)> {
    let mut args = args;
    let mut lang = "en".to_owned();
    if let Some(i) = args.iter().position(|a| a == "--lang") {
        if i + 1 >= args.len() {
            return Err((2, "--lang requires en or mn".into()));
        }
        lang = args
            .remove(i + 1)
            .into_string()
            .map_err(|_| (2, "--lang requires en or mn".to_owned()))?;
        args.remove(i);
        if lang != "en" && lang != "mn" {
            return Err((2, "--lang requires en or mn".into()));
        }
    }
    let mut vm = false;
    let mut cuda = false;
    let mut webgpu = false;
    if args.first().is_some_and(|a| a == "run") {
        if let Some(i) = args.iter().position(|a| a == "--backend") {
            vm = match args.get(i + 1).and_then(|v| v.to_str()) {
                Some("webgpu") => {
                    webgpu = true;
                    true
                }
                Some("cuda") => {
                    cuda = true;
                    true
                }
                Some("vm") => true,
                Some("interpreter") => false,
                _ => {
                    return Err((
                        2,
                        "--backend requires vm, cuda, webgpu or interpreter".into(),
                    ))
                }
            };
            args.drain(i..=i + 1);
        }
    }
    #[cfg(all(
        feature = "mlir",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))]
    let native_profile = native::parse_build(&mut args)?;
    let mut optimize = true;
    if vm || args.first().is_some_and(|a| a == "compile" || a == "build") {
        if let Some(i) = args.iter().position(|a| a == "--no-opt") {
            args.remove(i);
            optimize = false;
        }
    }
    let usage = concat!("Mongolia ", env!("CARGO_PKG_VERSION"), "\nmn run FILE [--backend interpreter|vm|cuda|webgpu] [--lang en|mn] (VM accepts --no-opt)\nmn build FILE_OR_DIRECTORY [--no-opt] (verified bytecode)\nmn compile FILE [--no-opt]\nmn exec FILE.mnbc\nmn verify FILE.mnbc\nmn disasm FILE.mnbc\nmn check FILE [--lang en|mn]\nmn test DIRECTORY\nmn init [DIRECTORY]\nmn --help\nmn --version\nOther commands are not implemented.");
    #[cfg(feature = "mlir")]
    let usage = &*format!("{usage}\nmn emit-mlir FILE (verified MLIR 19.1.7)");
    #[cfg(all(feature = "mlir", target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
    let usage = &*format!("{usage}\nmn build FILE_OR_DIRECTORY --target cpu [--profile debug|release | --opt-level 0|1|2|3] [--fast-math contract-matmul] (Linux x86-64 ELF, .native)");
    let command = args
        .first()
        .map_or(Some("--help"), |arg| arg.to_str())
        .ok_or_else(|| (2, usage.to_owned()))?;
    match command {
        "--help" | "--version" if args.len() <= 1 => {
            writeln!(
                std::io::stdout(),
                "{}",
                if command == "--help" {
                    usage
                } else {
                    concat!("mn ", env!("CARGO_PKG_VERSION"))
                }
            )
            .map_err(|e| (2, e.to_string()))?;
            Ok(())
        }
        "init" if args.len() <= 2 => {
            let dir = args.get(1).map_or(Path::new("."), Path::new);
            if dir.as_os_str().as_encoded_bytes().starts_with(b"-") {
                return Err((
                    2,
                    "Unknown init option. Prefix a relative directory beginning with '-' with ./"
                        .into(),
                ));
            }
            fs::create_dir_all(dir).map_err(|e| (2, e.to_string()))?;
            let manifest = dir.join("mn.toml");
            let source = dir.join("main.mn");
            for path in [&manifest, &source] {
                match path.symlink_metadata() {
                    Ok(_) => {
                        return Err((2, "init refuses to overwrite mn.toml or main.mn".into()))
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err((2, e.to_string())),
                }
            }
            scaffold::create(&manifest, &source, scaffold::MANIFEST, scaffold::SOURCE)
                .map_err(|e| (2, e.to_string()))?;
            writeln!(std::io::stdout(), "Created mn.toml and main.mn")
                .map_err(|e| (2, e.to_string()))?;
            Ok(())
        }
        "test" if args.len() == 2 => {
            let directory = Path::new(&args[1]);
            let tests = project::tests(directory)?;
            let src = directory.join("src");
            let root = if src.is_dir() {
                src.as_path()
            } else {
                directory
            };
            for case in tests {
                execute_with_root(
                    vec![
                        "run".into(),
                        case.into_os_string(),
                        "--backend".into(),
                        "vm".into(),
                        "--lang".into(),
                        lang.clone().into(),
                    ],
                    Some(root),
                )?;
            }
            Ok(())
        }
        "exec" | "verify" | "disasm" if args.len() == 2 => {
            use engine::machine::{Executable, Limits, MAX_BYTES};
            let mut bytes = Vec::new();
            fs::File::open(&args[1])
                .and_then(|f| f.take(MAX_BYTES as u64 + 1).read_to_end(&mut bytes))
                .map_err(|e| (2, e.to_string()))?;
            let msg = |e: &frontend::Error| {
                format!(
                    "{} @{}..{}: {}",
                    e.code,
                    e.span.start,
                    e.span.end,
                    mn_core::diagnostics::render_detail(e, &lang)
                )
            };
            let image = Executable::decode(&bytes).map_err(|e| (1, msg(&e)))?;
            let out = match command {
                "verify" => return Ok(()),
                "disasm" => image.disassemble(),
                _ => {
                    image
                        .execute(Limits::default())
                        .map_err(|t| (1, format!("{}\n{:?}", msg(&t.error), t.frames)))?
                        .0
                }
            };
            std::io::stdout()
                .write_all(out.as_bytes())
                .map_err(|e| (2, e.to_string()))
        }
        "run" | "compile" | "build" | "check" | "emit-mlir"
            if args.len() == 2 && (command != "emit-mlir" || cfg!(feature = "mlir")) =>
        {
            let requested = Path::new(&args[1]);
            let entry = project::entry(requested, command)?;
            let mut bytes = Vec::new();
            fs::File::open(&entry)
                .map_err(|e| (2, e.to_string()))?
                .take((frontend::MAX_SOURCE_BYTES + 1) as u64)
                .read_to_end(&mut bytes)
                .map_err(|e| (2, e.to_string()))?;
            if bytes.len() > frontend::MAX_SOURCE_BYTES {
                let detail = if lang == "mn" {
                    "Эх кодын хэмжээ 1 МиБ-аас хэтэрлээ"
                } else {
                    "source exceeds 1 MiB limit"
                };
                return Err((1, format!("E_LIMIT: {detail}")));
            }
            let source = String::from_utf8(bytes).map_err(|e| {
                let offset = e.utf8_error().valid_up_to();
                let message = if lang == "mn" {
                    format!("E_UTF8: {offset}-р байтаас эхлэн UTF-8 кодчилол буруу байна")
                } else {
                    format!("E_UTF8: invalid UTF-8 at byte {offset}")
                };
                (1, message)
            })?;

            let directory = root.or_else(|| entry.parent()).unwrap_or(Path::new("."));
            let mut sources = frontend::project::Sources::default();
            let program = sources.parse(source, |module| project::read(directory, module));
            let diag = |e: frontend::Error| {
                let message = if let Some((module, src, local)) = sources.locate(&e) {
                    let detail = diagnostic(src, &local, &lang);
                    if module.is_empty() {
                        detail
                    } else {
                        format!("{}: {detail}", module.replace("::", "/") + ".mn")
                    }
                } else {
                    diagnostic("", &e, &lang)
                };
                (1, message)
            };
            let mut p = program.map_err(diag)?;
            if command == "check"
                && requested.is_dir()
                && entry.ends_with("src/lib.mn")
                && !p.iter().any(|f| f.name == "main")
            {
                p.push(frontend::Function {
                    name: "main".into(),
                    params: Vec::new(),
                    body: Vec::new(),
                    result: frontend::Type::Unit,
                    span: frontend::Span::default(),
                });
            }
            let checked = engine::validate(&p).map_err(diag)?;
            #[cfg(feature = "mlir")]
            if command == "emit-mlir" {
                let (module, _) =
                    mlir::lower(checked.mir().map_err(diag)?, &sources, &entry, &lang, false)?;
                return mlir::emit(&module);
            }
            #[cfg(all(
                feature = "mlir",
                target_os = "linux",
                target_arch = "x86_64",
                target_env = "gnu"
            ))]
            if let Some(profile) = native_profile {
                let (module, sites) =
                    mlir::lower(checked.mir().map_err(diag)?, &sources, &entry, &lang, true)?;
                return native::build(&entry, &module, &sites, profile)
                    .map_err(|e| (2, e.to_string()));
            }
            if matches!(command, "compile" | "build") || vm {
                let image = checked
                    .mir()
                    .and_then(|mir| mir.compile(optimize))
                    .map_err(diag)?;
                if matches!(command, "compile" | "build") {
                    let bytes = image.encode().map_err(diag)?;
                    let path = entry.with_extension("mnbc");
                    let mut file = fs::File::create_new(&path).map_err(|e| (2, e.to_string()))?;
                    if let Err(e) = file.write_all(&bytes).and_then(|_| file.sync_all()) {
                        drop(file);
                        fs::remove_file(path).map_err(|cleanup| (2, format!("{e}; {cleanup}")))?;
                        return Err((2, e.to_string()));
                    }
                } else {
                    let output = if webgpu {
                        let path = std::env::current_exe()
                            .map_err(|e| (2, e.to_string()))?
                            .with_file_name("mn-webgpu-worker");
                        image.run_webgpu(&path)
                    } else if cuda {
                        let path = std::env::current_exe()
                            .map_err(|e| (2, e.to_string()))?
                            .with_file_name("mn-cuda-worker");
                        if !path.is_file() {
                            return Err((
                                2,
                                if lang == "mn" {
                                    "CUDA туслах програм олдсонгүй"
                                } else {
                                    "CUDA worker unavailable"
                                }
                                .into(),
                            ));
                        }
                        image.run_cuda(&path)
                    } else {
                        image.run()
                    }
                    .map_err(diag)?;
                    std::io::stdout()
                        .write_all(output.as_bytes())
                        .map_err(|e| (2, e.to_string()))?;
                }
            } else if command == "run" {
                let out = checked.run().map_err(diag)?;
                std::io::stdout()
                    .write_all(out.as_bytes())
                    .map_err(|e| (2, e.to_string()))?;
            }
            Ok(())
        }
        _ => Err((
            2,
            format!("Unsupported command or invalid arguments.\n{usage}"),
        )),
    }
}
fn main() -> ExitCode {
    match execute(env::args_os().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, message)) => {
            let _ = writeln!(std::io::stderr(), "{message}");
            ExitCode::from(code)
        }
    }
}
