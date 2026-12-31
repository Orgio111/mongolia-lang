#![forbid(unsafe_code)]
mod bench;
mod docgen;
mod lint;
mod pkg;
mod sbom_cmd;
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

fn check_not_mnmf(bytes: &[u8], lang: &str) -> Result<(), (u8, String)> {
    if bytes.starts_with(b"MNMF") {
        let msg = if lang == "mn" {
            "E_BINARY_MODEL: энэ нь бинар MNMF checkpoint (.mnmf) байна; 'mn ai inspect' командаар шалгана уу"
        } else {
            "E_BINARY_MODEL: binary MNMF checkpoint (.mnmf); inspect with 'mn ai inspect'"
        };
        return Err((1, msg.to_owned()));
    }
    Ok(())
}

#[derive(Default)]
struct ReplSession {
    defs: Vec<String>,
    lets: Vec<String>,
}

impl ReplSession {
    fn is_balanced(input: &str) -> bool {
        let mut depth: i32 = 0;
        let bytes = input.as_bytes();
        let mut i = 0;
        let mut in_str = false;
        while i < bytes.len() {
            let b = bytes[i];
            if in_str {
                if b == b'\\' {
                    i += 2;
                    continue;
                }
                if b == b'"' {
                    in_str = false;
                }
                i += 1;
                continue;
            }
            if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if b == b'"' {
                in_str = true;
            } else if b == b'{' || b == b'(' || b == b'[' {
                depth += 1;
            } else if b == b'}' || b == b')' || b == b']' {
                depth -= 1;
            }
            i += 1;
        }
        !in_str && depth <= 0
    }

    fn is_top_level_def(trimmed: &str) -> bool {
        [
            "fn ",
            "функц ",
            "pub ",
            "нийтийн ",
            "struct ",
            "бүтэц ",
            "enum ",
            "тоочилт ",
            "trait ",
            "шинж ",
            "impl ",
            "хэрэгжүүлэх ",
            "import ",
            "импорт ",
            "comptime ",
            "компиляцийн ",
            "extern ",
            "гадаад ",
            "kernel ",
            "цөм ",
            "@",
        ]
        .iter()
        .any(|p| trimmed.starts_with(p))
    }

    fn is_let_stmt(trimmed: &str) -> bool {
        trimmed.starts_with("let ") || trimmed.starts_with("хувьсагч ")
    }

    fn is_main_def(trimmed: &str) -> bool {
        trimmed.starts_with("fn main(")
            || trimmed.starts_with("fn main ")
            || trimmed.starts_with("функц main(")
            || trimmed.starts_with("функц main ")
    }

    fn run_source(source: &str) -> Result<String, frontend::Error> {
        let prog = frontend::parse(source)?;
        let checked = engine::validate(&prog)?;
        checked.run()
    }

    fn eval_line(&mut self, raw: &str, lang: &str) {
        use std::io::Write as _;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        let defs_src = self.defs.join("\n");
        let lets_src = self.lets.join("\n");
        let baseline = if self.lets.is_empty() {
            String::new()
        } else {
            Self::run_source(&format!("{defs_src}\nfn main() {{\n{lets_src}\n}}"))
                .unwrap_or_default()
        };
        if Self::is_top_level_def(trimmed) {
            let candidate = if Self::is_main_def(trimmed) {
                format!("{defs_src}\n{trimmed}")
            } else {
                format!("{defs_src}\n{trimmed}\nfn main() {{\n{lets_src}\n}}")
            };
            match frontend::parse(&candidate).and_then(|p| engine::validate(&p).map(|_| ())) {
                Ok(()) => {
                    if Self::is_main_def(trimmed) {
                        if let Ok(out) = Self::run_source(&candidate) {
                            print!("{out}");
                            let _ = std::io::stdout().flush();
                        }
                    } else {
                        self.defs.push(trimmed.to_owned());
                    }
                }
                Err(e) => eprintln!(
                    "{} {}",
                    e.code,
                    mn_core::diagnostics::render_detail(&e, lang)
                ),
            }
            return;
        }
        if Self::is_let_stmt(trimmed) {
            let stmt = if trimmed.ends_with(';') || trimmed.ends_with('}') {
                trimmed.to_owned()
            } else {
                format!("{trimmed};")
            };
            let candidate = format!("{defs_src}\nfn main() {{\n{lets_src}\n{stmt}\n}}");
            match Self::run_source(&candidate) {
                Ok(out) => {
                    let delta = out.strip_prefix(&baseline).unwrap_or(&out);
                    print!("{delta}");
                    let _ = std::io::stdout().flush();
                    self.lets.push(stmt);
                }
                Err(e) => eprintln!(
                    "{} {}",
                    e.code,
                    mn_core::diagnostics::render_detail(&e, lang)
                ),
            }
            return;
        }
        let stmt_form = if trimmed.ends_with(';') || trimmed.ends_with('}') {
            trimmed.to_owned()
        } else {
            format!("{trimmed};")
        };
        let is_print_stmt = trimmed.starts_with("print(")
            || trimmed.starts_with("хэвлэх(")
            || trimmed.starts_with("хэвлэ(")
            || trimmed.starts_with("if ")
            || trimmed.starts_with("хэрэв ")
            || trimmed.starts_with("while ")
            || trimmed.starts_with("зуур ")
            || trimmed.starts_with("for ")
            || trimmed.starts_with("бүр ")
            || trimmed.starts_with("loop ")
            || trimmed.starts_with("давтах ")
            || trimmed.starts_with("spawn ")
            || trimmed.starts_with("ажил ");
        let candidate = if is_print_stmt {
            format!("{defs_src}\nfn main() {{\n{lets_src}\n{stmt_form}\n}}")
        } else {
            let expr = trimmed.strip_suffix(';').unwrap_or(trimmed).trim();
            format!("{defs_src}\nfn main() {{\n{lets_src}\nprint({expr});\n}}")
        };
        let result = Self::run_source(&candidate).or_else(|first_err| {
            if !is_print_stmt {
                Self::run_source(&format!(
                    "{defs_src}\nfn main() {{\n{lets_src}\n{stmt_form}\n}}"
                ))
                .map_err(|_| first_err)
            } else {
                Err(first_err)
            }
        });
        match result {
            Ok(out) => {
                let delta = out.strip_prefix(&baseline).unwrap_or(&out);
                print!("{delta}");
                let _ = std::io::stdout().flush();
            }
            Err(e) => eprintln!(
                "{} {}",
                e.code,
                mn_core::diagnostics::render_detail(&e, lang)
            ),
        }
    }
}

fn execute(args: Vec<OsString>) -> Result<(), (u8, String)> {
    execute_with_root(args, None)
}
fn execute_with_root(args: Vec<OsString>, root: Option<&Path>) -> Result<(), (u8, String)> {
    if let Some(first) = args.first().and_then(|a| a.to_str()) {
        if matches!(
            first,
            "pkg" | "lint" | "doc" | "lsp" | "debug" | "bench" | "sbom"
        ) {
            let rest: Vec<String> = args[1..]
                .iter()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            return match first {
                "pkg" => pkg::run(&rest),
                "lint" => lint::run(&rest),
                "doc" => docgen::run(&rest),
                "bench" => bench::run(&rest),
                "sbom" => sbom_cmd::run(&rest),
                "lsp" => {
                    if rest.iter().any(|a| a == "--help" || a == "-h") {
                        let _ =
                            writeln!(std::io::stdout(), "mn lsp [--stdio] [--help] [--version]");
                        Ok(())
                    } else if rest.iter().any(|a| a == "--version") {
                        let _ = writeln!(std::io::stdout(), "mn-lsp {}", env!("CARGO_PKG_VERSION"));
                        Ok(())
                    } else {
                        mn_lsp::lsp::run_stdio().map_err(|e| (1, e.to_string()))
                    }
                }
                "debug" => match rest.first().map(String::as_str) {
                    Some("--help") | Some("-h") | None => {
                        let _ = writeln!(std::io::stdout(), "mn debug --dap | mn debug FILE");
                        Ok(())
                    }
                    Some("--dap") => mn_lsp::dap::run_stdio().map_err(|e| (1, e)),
                    Some(file) => {
                        let src = fs::read_to_string(file).map_err(|e| (1, e.to_string()))?;
                        let image = frontend::parse(&src)
                            .and_then(|p| engine::validate(&p)?.mir()?.compile(false))
                            .map_err(|e| (1, format!("{} {}", e.code, e.detail)))?;
                        let (out, _) = image
                            .execute_traced_locals(Default::default(), |f, b, i, span, locals| {
                                let line = src
                                    .get(..span.start.min(src.len()))
                                    .unwrap_or("")
                                    .bytes()
                                    .filter(|&x| x == b'\n')
                                    .count()
                                    + 1;
                                let _ = writeln!(
                                    std::io::stderr(),
                                    "fn#{f} block#{b} pc={i} line={line} locals={}",
                                    locals.len()
                                );
                            })
                            .map_err(|e| (1, format!("{} {}", e.error.code, e.error.detail)))?;
                        let _ = std::io::stdout().write_all(out.as_bytes());
                        Ok(())
                    }
                },
                _ => unreachable!(),
            };
        }
    }
    let mut args = args;
    let mut error_format_json = false;
    if let Some(i) = args.iter().position(|a| {
        a == "--error-format" || a.to_str().is_some_and(|s| s.starts_with("--error-format="))
    }) {
        let val = if let Some(s) = args[i]
            .to_str()
            .and_then(|s| s.strip_prefix("--error-format="))
        {
            let owned = s.to_owned();
            args.remove(i);
            owned
        } else {
            if i + 1 >= args.len() {
                return Err((2, "--error-format requires text or json".into()));
            }
            let owned = args
                .remove(i + 1)
                .into_string()
                .map_err(|_| (2, "--error-format requires text or json".to_owned()))?;
            args.remove(i);
            owned
        };
        match val.as_str() {
            "json" => error_format_json = true,
            "text" => error_format_json = false,
            _ => return Err((2, "--error-format requires text or json".into())),
        }
    }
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
    let mut jit = false;
    let mut cuda = false;
    let mut webgpu = false;
    if args.first().is_some_and(|a| a == "run") {
        if let Some(i) = args.iter().position(|a| a == "--jit") {
            args.remove(i);
            jit = true;
            vm = true;
        }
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
                Some("jit") => {
                    jit = true;
                    true
                }
                Some("vm") => true,
                Some("interpreter") => false,
                _ => {
                    return Err((
                        2,
                        "--backend requires vm, jit, cuda, webgpu or interpreter".into(),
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
    let mut use_cache = false;
    if args.first().is_some_and(|a| a == "build") {
        if let Some(i) = args.iter().position(|a| a == "--cache") {
            args.remove(i);
            use_cache = true;
        }
    }
    let usage = concat!("Mongolia ", env!("CARGO_PKG_VERSION"), "\nmn run FILE [--backend interpreter|vm|jit|cuda|webgpu] [--jit] [--lang en|mn] (VM accepts --no-opt)\nmn build FILE_OR_DIRECTORY [--no-opt] (verified bytecode)\nmn compile FILE [--no-opt]\nmn bootstrap FILE_OR_DIRECTORY [--root DIR] [-- ARGS...]\nmn exec FILE.mnbc\nmn verify FILE.mnbc\nmn disasm FILE.mnbc\nmn check FILE [--lang en|mn]\nmn test DIRECTORY\nmn hardware [--json]\nmn ai <train|eval|infer|quantize|distill|bench|hardware|devices|inspect|...>\nmn pkg <init|add|remove|update|lock|tree|verify|audit|keygen|sign|verify-sig>\nmn lint FILE_OR_DIR [--format=text|json] [--deny-warnings]\nmn doc FILE_OR_DIR [--format=md|html] [-o OUT_DIR]\nmn lsp [--stdio]\nmn debug --dap | FILE\nmn bench FILE [--runs N] [--warmup N] [--backend interpreter|vm|jit] [--format=text|json|md]\nmn sbom [--verify] [--output PATH] [--cyclonedx PATH]\nmn init [DIRECTORY]\nmn fmt FILE [--check|--to-mn|--to-en|--stdout]\nmn verify-contracts FILE [--error-format=json] [--lang en|mn]\nmn bindgen FILE [--c|--wit|--wasm|--python|--rust|--all] [-o OUT_DIR]\nmn cache hash FILE | status [DIR] | clear [DIR]\nmn kernel-ir FILE\nmn repl\nmn --help\nmn --version");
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
        "bootstrap" if args.len() >= 2 => {
            let requested = Path::new(&args[1]);
            let mut boot_root = Path::new(".");
            let mut pass_args: Vec<String> = Vec::new();
            let mut idx = 2;
            while idx < args.len() {
                if args[idx] == "--root" {
                    idx += 1;
                    let Some(r) = args.get(idx) else {
                        return Err((2, "--root requires a directory".into()));
                    };
                    boot_root = Path::new(r);
                    idx += 1;
                } else if args[idx] == "--" {
                    idx += 1;
                    for a in &args[idx..] {
                        let s = a
                            .to_str()
                            .ok_or_else(|| (2, "bootstrap arguments must be valid UTF-8".into()))?;
                        pass_args.push(s.to_owned());
                    }
                    break;
                } else {
                    return Err((2, usage.to_owned()));
                }
            }
            let entry = project::entry(requested, "run")?;
            let mut bytes = Vec::new();
            fs::File::open(&entry)
                .map_err(|e| (2, e.to_string()))?
                .take((frontend::MAX_SOURCE_BYTES + 1) as u64)
                .read_to_end(&mut bytes)
                .map_err(|e| (2, e.to_string()))?;
            if bytes.len() > frontend::MAX_SOURCE_BYTES {
                return Err((1, "E_LIMIT: source exceeds 1 MiB limit".into()));
            }
            let source = String::from_utf8(bytes).map_err(|e| {
                (
                    1,
                    format!(
                        "E_UTF8: invalid UTF-8 at byte {}",
                        e.utf8_error().valid_up_to()
                    ),
                )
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
            let p = program.map_err(diag)?;
            let out = engine::run_bootstrap(
                &p,
                boot_root,
                &pass_args,
                engine::BootstrapBudget::default(),
            )
            .map_err(diag)?;
            std::io::stdout()
                .write_all(out.as_bytes())
                .map_err(|e| (2, e.to_string()))
        }
        "hardware" if args.len() <= 2 => {
            let profile = mn_core::hardware::detect(std::time::Duration::from_secs(5));
            if args.get(1).is_some_and(|a| a == "--json") {
                let f = &profile.features;
                let gpu = profile.gpu.as_ref().map_or("null".to_owned(), |(n, cc, t, fr, d)| {
                    format!("{{\"name\":\"{}\",\"compute_capability\":\"{}\",\"memory_total_mib\":{},\"memory_free_mib\":{},\"driver\":\"{}\"}}", n.replace('"', "'"), cc, t, fr, d)
                });
                writeln!(
                    std::io::stdout(),
                    "{{\"cpu_model\":\"{}\",\"logical_cores\":{},\"avx2\":{},\"fma\":{},\"avx_vnni\":{},\"nvcc_present\":{},\"gpu\":{}}}",
                    profile.cpu_model.replace('"', "'"),
                    profile.logical_cores,
                    f.avx2,
                    f.fma,
                    f.avx_vnni,
                    profile.nvcc_present,
                    gpu
                )
                .map_err(|e| (2, e.to_string()))?;
            } else {
                write!(std::io::stdout(), "{}", mn_core::hardware::render(&profile))
                    .map_err(|e| (2, e.to_string()))?;
            }
            Ok(())
        }
        "ai" if args.len() >= 2 => {
            let sub = args[1].to_str().unwrap_or("");
            match sub {
                "hardware" | "devices" => {
                    if args.len() > 3
                        || (args.len() == 3 && args[2] != "--json")
                        || (sub == "devices" && args.len() == 3)
                    {
                        return Err((2, usage.to_owned()));
                    }
                    let profile = mn_core::hardware::detect(std::time::Duration::from_secs(5));
                    if args.len() == 3 {
                        let f = &profile.features;
                        let gpu = profile.gpu.as_ref().map_or("null".to_owned(), |(n, cc, t, fr, d)| {
                            format!("{{\"name\":\"{}\",\"compute_capability\":\"{}\",\"memory_total_mib\":{},\"memory_free_mib\":{},\"driver\":\"{}\"}}", n.replace('"', "'"), cc, t, fr, d)
                        });
                        writeln!(
                            std::io::stdout(),
                            "{{\"cpu_model\":\"{}\",\"logical_cores\":{},\"avx2\":{},\"fma\":{},\"avx_vnni\":{},\"nvcc_present\":{},\"gpu\":{}}}",
                            profile.cpu_model.replace('"', "'"),
                            profile.logical_cores,
                            f.avx2,
                            f.fma,
                            f.avx_vnni,
                            profile.nvcc_present,
                            gpu
                        )
                        .map_err(|e| (2, e.to_string()))?;
                    } else {
                        write!(std::io::stdout(), "{}", mn_core::hardware::render(&profile))
                            .map_err(|e| (2, e.to_string()))?;
                    }
                    Ok(())
                }
                "inspect" if args.len() == 3 => {
                    use std::io::Read as _;
                    let path = Path::new(&args[2]);
                    let mut bytes = Vec::new();
                    fs::File::open(path)
                        .and_then(|f| f.take(256 * 1024 * 1024 + 1).read_to_end(&mut bytes))
                        .map_err(|e| (2, e.to_string()))?;
                    if bytes.len() > 256 * 1024 * 1024 {
                        return Err((2, "model exceeds 256 MiB inspect limit".into()));
                    }
                    let model = mn_core::model_format::read_model(&bytes, &[])
                        .map_err(|e| (1, e.to_string()))?;
                    let params = model.parameter_count().map_err(|e| (1, e.to_string()))?;
                    writeln!(std::io::stdout(), "architecture={}", model.architecture)
                        .map_err(|e| (2, e.to_string()))?;
                    writeln!(std::io::stdout(), "parameters={params}")
                        .map_err(|e| (2, e.to_string()))?;
                    for t in &model.tensors {
                        writeln!(
                            std::io::stdout(),
                            "tensor {} shape={:?} elements={}",
                            t.name,
                            t.shape,
                            t.data.len()
                        )
                        .map_err(|e| (2, e.to_string()))?;
                    }
                    Ok(())
                }
                _ => {
                    let strs: Vec<String> = args[1..]
                        .iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect();
                    let forwarded = if sub == "train"
                        && strs
                            .iter()
                            .any(|s| s == "--model" || s == "--data" || s == "--out")
                    {
                        let mut data = None;
                        let mut out = None;
                        let mut steps = "20".to_string();
                        let mut rate = "0.03".to_string();
                        let mut seed = "42".to_string();
                        let mut model_kind = "transformer".to_string();
                        let mut i = 1usize;
                        while i < strs.len() {
                            match strs[i].as_str() {
                                "--model" if i + 1 < strs.len() => {
                                    model_kind = strs[i + 1].clone();
                                    i += 2;
                                }
                                "--data" if i + 1 < strs.len() => {
                                    data = Some(strs[i + 1].clone());
                                    i += 2;
                                }
                                "--out" if i + 1 < strs.len() => {
                                    out = Some(strs[i + 1].clone());
                                    i += 2;
                                }
                                "--steps" if i + 1 < strs.len() => {
                                    steps = strs[i + 1].clone();
                                    i += 2;
                                }
                                "--rate" if i + 1 < strs.len() => {
                                    rate = strs[i + 1].clone();
                                    i += 2;
                                }
                                "--seed" if i + 1 < strs.len() => {
                                    seed = strs[i + 1].clone();
                                    i += 2;
                                }
                                other => {
                                    return Err((2, format!("unknown mn ai train option {other}")));
                                }
                            }
                        }
                        let (Some(d), Some(o)) = (data, out) else {
                            return Err((2, "mn ai train requires --data PATH --out PATH".into()));
                        };
                        match model_kind.as_str() {
                            "transformer" => vec![
                                "transformer-train".into(),
                                d,
                                o,
                                "--steps".into(),
                                steps,
                                "--rate".into(),
                                rate,
                                "--seed".into(),
                                seed,
                            ],
                            "nano" => vec![
                                "nano-train".into(),
                                d,
                                o,
                                "--steps".into(),
                                steps,
                                "--rate".into(),
                                rate,
                                "--seed".into(),
                                seed,
                                "--size".into(),
                                "tiny".into(),
                            ],
                            "linear" => vec![
                                "train".into(),
                                d,
                                o,
                                "--steps".into(),
                                steps,
                                "--rate".into(),
                                rate,
                                "--seed".into(),
                                seed,
                            ],
                            other => {
                                return Err((
                                    2,
                                    format!("unknown --model {other} (transformer|nano|linear)"),
                                ));
                            }
                        }
                    } else if sub == "infer" && strs.len() >= 2 {
                        let mut v = vec!["transformer-generate".to_string()];
                        v.extend_from_slice(&strs[1..]);
                        v
                    } else if sub == "eval" && strs.len() == 3 {
                        // Auto-detect transformer MNMF checkpoints for `mn ai eval`.
                        let is_tf = fs::read(&strs[1])
                            .ok()
                            .and_then(|b| {
                                mn_core::model_format::read_model(
                                    &b,
                                    &[mn_train::atomic_ckpt::ARCH_TRANSFORMER_V1],
                                )
                                .ok()
                            })
                            .is_some();
                        if is_tf {
                            vec!["transformer-eval".into(), strs[1].clone(), strs[2].clone()]
                        } else {
                            strs
                        }
                    } else {
                        strs
                    };
                    let msg = mn_train::run_cli(&forwarded)?;
                    writeln!(std::io::stdout(), "{msg}").map_err(|e| (2, e.to_string()))?;
                    Ok(())
                }
            }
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
        "fmt" if args.len() >= 2 => {
            use std::io::Read as _;
            let mut check_only = false;
            let mut to_stdout = false;
            let mut target = frontend::ScriptTarget::Preserve;
            let mut file_arg: Option<OsString> = None;
            for a in args.iter().skip(1) {
                match a.to_str() {
                    Some("--check") => check_only = true,
                    Some("--stdout") => to_stdout = true,
                    Some("--to-mn") => target = frontend::ScriptTarget::ToMn,
                    Some("--to-en") => target = frontend::ScriptTarget::ToEn,
                    _ if file_arg.is_none() => file_arg = Some(a.clone()),
                    _ => return Err((2, usage.to_owned())),
                }
            }
            let Some(file_os) = file_arg else {
                return Err((2, usage.to_owned()));
            };
            let path = Path::new(&file_os);
            let mut bytes = Vec::new();
            fs::File::open(path)
                .map_err(|e| (2, e.to_string()))?
                .take((frontend::MAX_SOURCE_BYTES + 1) as u64)
                .read_to_end(&mut bytes)
                .map_err(|e| (2, e.to_string()))?;
            if bytes.len() > frontend::MAX_SOURCE_BYTES {
                return Err((1, "E_LIMIT: source exceeds 1 MiB limit".into()));
            }
            check_not_mnmf(&bytes, &lang)?;
            let source = String::from_utf8(bytes).map_err(|e| {
                (
                    1,
                    format!(
                        "E_UTF8: invalid UTF-8 at byte {}",
                        e.utf8_error().valid_up_to()
                    ),
                )
            })?;
            let formatted = frontend::format_source(&source, target).map_err(|e| {
                if error_format_json {
                    (
                        1,
                        mn_core::diagnostics::render_json(
                            &source,
                            &path.display().to_string(),
                            &e,
                            &lang,
                        ),
                    )
                } else {
                    (1, format!("{}: {}", e.code, e.detail))
                }
            })?;
            if check_only {
                if formatted != source {
                    return Err((1, "formatting differs".into()));
                }
                return Ok(());
            }
            if to_stdout {
                std::io::stdout()
                    .write_all(formatted.as_bytes())
                    .map_err(|e| (2, e.to_string()))?;
                return Ok(());
            }
            if formatted != source {
                let tmp = path.with_extension("mn.fmt.tmp");
                fs::write(&tmp, &formatted).map_err(|e| (2, e.to_string()))?;
                fs::rename(&tmp, path).map_err(|e| (2, e.to_string()))?;
            }
            Ok(())
        }
        "verify-contracts" if args.len() == 2 => {
            use std::io::Read as _;
            let path = Path::new(&args[1]);
            let mut bytes = Vec::new();
            fs::File::open(path)
                .map_err(|e| (2, e.to_string()))?
                .take((frontend::MAX_SOURCE_BYTES + 1) as u64)
                .read_to_end(&mut bytes)
                .map_err(|e| (2, e.to_string()))?;
            if bytes.len() > frontend::MAX_SOURCE_BYTES {
                return Err((1, "E_LIMIT: source exceeds 1 MiB limit".into()));
            }
            let source = String::from_utf8(bytes)
                .map_err(|e| (1, format!("E_UTF8: {}", e.utf8_error().valid_up_to())))?;
            let directory = root.or_else(|| path.parent()).unwrap_or(Path::new("."));
            let mut sources = frontend::project::Sources::default();
            let program = sources
                .parse(source.clone(), |module| project::read(directory, module))
                .map_err(|e| {
                    if error_format_json {
                        (
                            1,
                            mn_core::diagnostics::render_json(
                                &source,
                                &path.display().to_string(),
                                &e,
                                &lang,
                            ),
                        )
                    } else {
                        (1, diagnostic(&source, &e, &lang))
                    }
                })?;
            let report = mn_verify::verify_program(&program);
            if report.is_ok() {
                writeln!(
                    std::io::stdout(),
                    "{}",
                    if error_format_json {
                        format!(
                            "{{\"status\":\"ok\",\"functions_checked\":{},\"contracts_checked\":{},\"eliminated_bounds_checks\":{},\"violations\":[]}}",
                            report.functions_checked,
                            report.contracts_checked,
                            report.eliminated_bounds_checks
                        )
                    } else {
                        format!(
                            "OK: functions={} contracts={} eliminated_bounds_checks={}",
                            report.functions_checked,
                            report.contracts_checked,
                            report.eliminated_bounds_checks
                        )
                    }
                )
                .map_err(|e| (2, e.to_string()))?;
                Ok(())
            } else if error_format_json {
                let items: Vec<String> = report
                    .violations
                    .iter()
                    .map(|v| {
                        let fe = frontend::Error {
                            span: v.span,
                            code: v.code,
                            detail: v.detail.clone(),
                        };
                        mn_core::diagnostics::render_json(
                            &source,
                            &path.display().to_string(),
                            &fe,
                            &lang,
                        )
                    })
                    .collect();
                Err((
                    1,
                    format!(
                        "{{\"status\":\"failed\",\"functions_checked\":{},\"contracts_checked\":{},\"eliminated_bounds_checks\":{},\"violations\":[{}]}}",
                        report.functions_checked,
                        report.contracts_checked,
                        report.eliminated_bounds_checks,
                        items.join(",")
                    ),
                ))
            } else {
                let mut msg = String::new();
                for v in &report.violations {
                    let fe = frontend::Error {
                        span: v.span,
                        code: v.code,
                        detail: v.detail.clone(),
                    };
                    if !msg.is_empty() {
                        msg.push('\n');
                    }
                    msg.push_str(&diagnostic(&source, &fe, &lang));
                }
                Err((1, msg))
            }
        }
        "bindgen" if args.len() >= 2 => {
            use std::io::Read as _;
            let mut want_c = false;
            let mut want_wit = false;
            let mut want_wasm = false;
            let mut want_py = false;
            let mut want_rs = false;
            let mut out_dir = Path::new(".").to_path_buf();
            let mut file_arg: Option<OsString> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].to_str() {
                    Some("--c") => want_c = true,
                    Some("--wit") => want_wit = true,
                    Some("--wasm") => want_wasm = true,
                    Some("--python") => want_py = true,
                    Some("--rust") => want_rs = true,
                    Some("--all") => {
                        want_c = true;
                        want_wit = true;
                        want_wasm = true;
                        want_py = true;
                        want_rs = true;
                    }
                    Some("-o") => {
                        i += 1;
                        let Some(d) = args.get(i) else {
                            return Err((2, "-o requires an output directory".into()));
                        };
                        out_dir = Path::new(d).to_path_buf();
                    }
                    _ if file_arg.is_none() => file_arg = Some(args[i].clone()),
                    _ => return Err((2, usage.to_owned())),
                }
                i += 1;
            }
            if !want_c && !want_wit && !want_wasm && !want_py && !want_rs {
                want_c = true;
                want_wit = true;
                want_wasm = true;
                want_py = true;
                want_rs = true;
            }
            let Some(file_os) = file_arg else {
                return Err((2, usage.to_owned()));
            };
            let path = Path::new(&file_os);
            let mut bytes = Vec::new();
            fs::File::open(path)
                .map_err(|e| (2, e.to_string()))?
                .take((frontend::MAX_SOURCE_BYTES + 1) as u64)
                .read_to_end(&mut bytes)
                .map_err(|e| (2, e.to_string()))?;
            let source = String::from_utf8(bytes)
                .map_err(|e| (1, format!("E_UTF8: {}", e.utf8_error().valid_up_to())))?;
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("module");
            let ffi = mn_ffi::FfiModule::from_source(stem, &source).map_err(|e| (1, e))?;
            fs::create_dir_all(&out_dir).map_err(|e| (2, e.to_string()))?;
            let mut generated = Vec::new();
            if want_c {
                let h = out_dir.join(format!("{}.h", ffi.name));
                fs::write(&h, mn_ffi::generate_header(&ffi).map_err(|e| (1, e))?)
                    .map_err(|e| (2, e.to_string()))?;
                generated.push(h.display().to_string());
                let c = out_dir.join(format!("{}_abi.c", ffi.name));
                fs::write(&c, mn_ffi::generate_c_impl(&ffi).map_err(|e| (1, e))?)
                    .map_err(|e| (2, e.to_string()))?;
                generated.push(c.display().to_string());
            }
            if want_wit {
                let wit = out_dir.join(format!("{}.wit", ffi.name));
                fs::write(&wit, mn_ffi::generate_wit(&ffi).map_err(|e| (1, e))?)
                    .map_err(|e| (2, e.to_string()))?;
                generated.push(wit.display().to_string());
            }
            if want_wasm {
                let wasm = out_dir.join(format!("{}.wasm", ffi.name));
                fs::write(&wasm, mn_ffi::emit_wasm(&ffi).map_err(|e| (1, e))?)
                    .map_err(|e| (2, e.to_string()))?;
                generated.push(wasm.display().to_string());
                let mjs = out_dir.join(format!("{}.mjs", ffi.name));
                fs::write(&mjs, mn_ffi::generate_js_wrapper(&ffi))
                    .map_err(|e| (2, e.to_string()))?;
                generated.push(mjs.display().to_string());
            }
            if want_py {
                let py = out_dir.join(format!("{}.py", ffi.name));
                fs::write(
                    &py,
                    mn_ffi::generate_python_ctypes(&ffi).map_err(|e| (1, e))?,
                )
                .map_err(|e| (2, e.to_string()))?;
                generated.push(py.display().to_string());
            }
            if want_rs {
                let rs = out_dir.join(format!("{}_bindings.rs", ffi.name));
                fs::write(
                    &rs,
                    mn_ffi::generate_rust_bindings(&ffi).map_err(|e| (1, e))?,
                )
                .map_err(|e| (2, e.to_string()))?;
                generated.push(rs.display().to_string());
            }
            writeln!(std::io::stdout(), "Generated: {}", generated.join(", "))
                .map_err(|e| (2, e.to_string()))?;
            Ok(())
        }
        "cache" if args.len() >= 2 => {
            use std::io::Read as _;
            let sub = args[1].to_str().unwrap_or("");
            match sub {
                "hash" if args.len() == 3 => {
                    let path = Path::new(&args[2]);
                    let mut bytes = Vec::new();
                    fs::File::open(path)
                        .map_err(|e| (2, e.to_string()))?
                        .take((frontend::MAX_SOURCE_BYTES + 1) as u64)
                        .read_to_end(&mut bytes)
                        .map_err(|e| (2, e.to_string()))?;
                    let source = String::from_utf8(bytes)
                        .map_err(|e| (1, format!("E_UTF8: {}", e.utf8_error().valid_up_to())))?;
                    let dir = root.or_else(|| path.parent()).unwrap_or(Path::new("."));
                    let mut sources = frontend::project::Sources::default();
                    let prog = sources
                        .parse(source, |m| project::read(dir, m))
                        .map_err(|e| (1, format!("{}: {}", e.code, e.detail)))?;
                    let checked = engine::validate(&prog)
                        .map_err(|e| (1, format!("{}: {}", e.code, e.detail)))?;
                    let key = mn_cache::hir_content_hash(&checked);
                    writeln!(std::io::stdout(), "{key}").map_err(|e| (2, e.to_string()))?;
                    Ok(())
                }
                "status" if args.len() <= 3 => {
                    let dir = args.get(2).map_or(Path::new(".mn-cache"), Path::new);
                    let store = mn_cache::CacheStore::open(dir).map_err(|e| (1, e))?;
                    let st = store.status().map_err(|e| (1, e))?;
                    writeln!(
                        std::io::stdout(),
                        "dir={} entries={} bytes={}",
                        st.dir.display(),
                        st.entries,
                        st.total_bytes
                    )
                    .map_err(|e| (2, e.to_string()))?;
                    Ok(())
                }
                "clear" if args.len() <= 3 => {
                    let dir = args.get(2).map_or(Path::new(".mn-cache"), Path::new);
                    let store = mn_cache::CacheStore::open(dir).map_err(|e| (1, e))?;
                    let removed = store.clear().map_err(|e| (1, e))?;
                    writeln!(std::io::stdout(), "removed={removed}")
                        .map_err(|e| (2, e.to_string()))?;
                    Ok(())
                }
                _ => Err((2, usage.to_owned())),
            }
        }
        "kernel-ir" if args.len() == 2 => {
            use std::io::Read as _;
            let path = Path::new(&args[1]);
            let mut bytes = Vec::new();
            fs::File::open(path)
                .map_err(|e| (2, e.to_string()))?
                .take((frontend::MAX_SOURCE_BYTES + 1) as u64)
                .read_to_end(&mut bytes)
                .map_err(|e| (2, e.to_string()))?;
            let source = String::from_utf8(bytes)
                .map_err(|e| (1, format!("E_UTF8: {}", e.utf8_error().valid_up_to())))?;
            let dir = root.or_else(|| path.parent()).unwrap_or(Path::new("."));
            let mut sources = frontend::project::Sources::default();
            let prog = sources
                .parse(source, |m| project::read(dir, m))
                .map_err(|e| (1, format!("{}: {}", e.code, e.detail)))?;
            let kernels = mn_core::engine::kernel::lower_kernels(&prog);
            for k in &kernels {
                write!(std::io::stdout(), "{}\n{}", k.cpu_simd_ir, k.gpu_wgsl_ir)
                    .map_err(|e| (2, e.to_string()))?;
            }
            if kernels.is_empty() {
                writeln!(std::io::stdout(), "no tile kernels declared")
                    .map_err(|e| (2, e.to_string()))?;
            }
            Ok(())
        }
        "repl" if args.len() == 1 => {
            use std::io::{BufRead, Write as _};
            let stdin = std::io::stdin();
            let mut lines = stdin.lock().lines();
            let mut session = ReplSession::default();
            let mut buf = String::new();
            loop {
                eprint!("{}", if buf.is_empty() { "> " } else { "... " });
                let _ = std::io::stderr().flush();
                let Some(line) = lines.next() else {
                    if !buf.trim().is_empty() {
                        session.eval_line(&buf, &lang);
                    }
                    break;
                };
                let Ok(line) = line else { break };
                let trimmed = line.trim();
                if buf.is_empty() && (trimmed == ".quit" || trimmed == ".exit") {
                    break;
                }
                if buf.is_empty() && trimmed.is_empty() {
                    continue;
                }
                if !buf.is_empty() {
                    buf.push('\n');
                }
                buf.push_str(&line);
                if ReplSession::is_balanced(&buf) {
                    session.eval_line(&buf, &lang);
                    buf.clear();
                }
            }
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
            check_not_mnmf(&bytes, &lang)?;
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
                    if error_format_json {
                        let fname = if module.is_empty() {
                            entry.display().to_string()
                        } else {
                            module.replace("::", "/") + ".mn"
                        };
                        mn_core::diagnostics::render_json(src, &fname, &local, &lang)
                    } else {
                        let detail = diagnostic(src, &local, &lang);
                        if module.is_empty() {
                            detail
                        } else {
                            format!("{}: {detail}", module.replace("::", "/") + ".mn")
                        }
                    }
                } else if error_format_json {
                    mn_core::diagnostics::render_json("", &entry.display().to_string(), &e, &lang)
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
                    meta: Default::default(),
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
                if command == "build" && use_cache {
                    let key = mn_cache::hir_content_hash(&checked);
                    let store = mn_cache::CacheStore::open(directory.join(".mn-cache"))
                        .map_err(|e| (1, e))?;
                    let bytes = if let Some(hit) = store.get(&key).map_err(|e| (1, e))? {
                        writeln!(std::io::stdout(), "cache hit {key}")
                            .map_err(|e| (2, e.to_string()))?;
                        hit
                    } else {
                        let image = checked
                            .mir()
                            .and_then(|mir| mir.compile(optimize))
                            .map_err(diag)?;
                        let encoded = image.encode().map_err(diag)?;
                        store.put(&key, &encoded).map_err(|e| (1, e))?;
                        writeln!(std::io::stdout(), "cache miss {key}")
                            .map_err(|e| (2, e.to_string()))?;
                        encoded
                    };
                    let path = entry.with_extension("mnbc");
                    fs::write(&path, &bytes).map_err(|e| (2, e.to_string()))?;
                    return Ok(());
                }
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
                    } else if jit {
                        image
                            .execute_jit(mn_core::engine::machine::Limits::default())
                            .map(|(out, _, _)| out)
                            .map_err(|t| t.error)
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
