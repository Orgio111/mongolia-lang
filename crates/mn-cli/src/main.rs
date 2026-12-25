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
mod ecosystem;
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
    let mut cuda = false;
    let mut webgpu = false;
    let mut jit = false;
    if args.first().is_some_and(|a| a == "run") {
        if let Some(i) = args.iter().position(|a| a == "--jit") {
            jit = true;
            args.remove(i);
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
                Some("vm") => true,
                Some("jit") => {
                    jit = true;
                    false
                }
                Some("interpreter") => false,
                _ => {
                    return Err((
                        2,
                        "--backend requires vm, cuda, webgpu, jit or interpreter".into(),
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
    let mut emit_ir: Option<String> = None;
    let mut aot_release = false;
    let mut aot_kind = mn_ir::aot::ArtifactKind::Executable;
    let mut aot_debug = false;
    let mut aot_out: Option<std::path::PathBuf> = None;
    let mut aot_link_libs: Vec<String> = Vec::new();
    let mut aot_link_dirs: Vec<std::path::PathBuf> = Vec::new();
    if args.first().is_some_and(|a| a == "build") {
        if let Some(i) = args.iter().position(|a| a == "--cache") {
            args.remove(i);
            use_cache = true;
        }
        if let Some(i) = args
            .iter()
            .position(|a| a.to_str().is_some_and(|s| s.starts_with("--emit=")))
        {
            let val = args.remove(i).into_string().unwrap_or_default();
            let fmt = val.strip_prefix("--emit=").unwrap_or("").to_owned();
            if !matches!(fmt.as_str(), "hir" | "ssa" | "tir" | "llvm" | "mlir") {
                return Err((2, "--emit requires hir, ssa, tir, llvm, or mlir".into()));
            }
            emit_ir = Some(fmt);
        }
        if let Some(i) = args.iter().position(|a| a == "--release") {
            args.remove(i);
            aot_release = true;
        }
        if let Some(i) = args.iter().position(|a| a == "--static-lib") {
            args.remove(i);
            aot_kind = mn_ir::aot::ArtifactKind::StaticLib;
            aot_release = true;
        }
        if let Some(i) = args.iter().position(|a| a == "--shared-lib") {
            args.remove(i);
            aot_kind = mn_ir::aot::ArtifactKind::SharedLib;
            aot_release = true;
        }
        if let Some(i) = args.iter().position(|a| a == "-g") {
            args.remove(i);
            aot_debug = true;
        }
        if emit_ir.is_some() || aot_release {
            while let Some(i) = args.iter().position(|a| a == "-o") {
                if i + 1 >= args.len() {
                    return Err((2, "-o requires an output path".into()));
                }
                let p = args.remove(i + 1);
                args.remove(i);
                aot_out = Some(std::path::PathBuf::from(p));
            }
            while let Some(i) = args.iter().position(|a| a == "--link-lib") {
                if i + 1 >= args.len() {
                    return Err((2, "--link-lib requires a library name".into()));
                }
                let l = args.remove(i + 1).into_string().unwrap_or_default();
                args.remove(i);
                aot_link_libs.push(l);
            }
            while let Some(i) = args.iter().position(|a| a == "--link-dir") {
                if i + 1 >= args.len() {
                    return Err((2, "--link-dir requires a directory".into()));
                }
                let d = args.remove(i + 1);
                args.remove(i);
                aot_link_dirs.push(std::path::PathBuf::from(d));
            }
        }
    }
    let usage = concat!("Mongolia ", env!("CARGO_PKG_VERSION"), "\nmn run FILE [--backend interpreter|vm|cuda|webgpu|jit] [--jit] [--lang en|mn] (VM accepts --no-opt)\nmn build FILE_OR_DIRECTORY [--no-opt] [--cache] [--emit=hir|ssa|tir|llvm|mlir] [--release] [--static-lib|--shared-lib] [-g] [-o OUT]\nmn compile FILE [--no-opt]\nmn bootstrap FILE_OR_DIRECTORY [--root DIR] [-- ARGS...]\nmn exec FILE.mnbc\nmn verify FILE.mnbc\nmn disasm FILE.mnbc\nmn check FILE [--lang en|mn]\nmn test DIRECTORY
    mn hardware [--json]\nmn ai hardware [--json]\nmn ai devices\nmn ai inspect MODEL.mn\nmn init [DIRECTORY]\nmn fmt FILE [--check|--to-mn|--to-en|--stdout]\nmn verify-contracts FILE [--error-format=json] [--lang en|mn]\nmn bindgen FILE [--c|--wit|--wasm|--python|--rust|--all] [-o OUT_DIR]\nmn cache hash FILE | status [DIR] | clear [DIR]\nmn kernel-ir FILE\nmn self-update NEW_BINARY [--dest PATH]\nmn pkg init|add|remove|update|build|publish --local DIR|verify\nmn lint FILE_OR_DIR [--json]\nmn doc FILE_OR_DIR [--format md|html] [-o OUT]\nmn bench [FILE] [--iters N] [--json]\nmn profile FILE [--json]\nmn release keygen|sign|verify|sbom [--format spdx|cyclonedx|slsa] [-o OUT]\nmn repl\nmn --help\nmn --version\nOther commands are not implemented.");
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
                "train-demo" => {
                    let mut steps = 40usize;
                    if let Some(i) = args.iter().position(|a| a == "--steps") {
                        steps = args
                            .get(i + 1)
                            .and_then(|s| s.to_str())
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(40)
                            .clamp(1, 500);
                    }
                    let cfg = mn_ai::transformer::TransformerConfig::tiny(32);
                    let mut model =
                        mn_ai::transformer::TransformerModel::new(cfg, 42).map_err(|e| (1, e))?;
                    let tokens = [1usize, 3, 5, 7, 9, 11, 2, 4];
                    let targets = [3usize, 5, 7, 9, 11, 2, 4, 6];
                    let adam = mn_gpu::optim::AdamWConfig {
                        lr: 0.03,
                        ..Default::default()
                    };
                    let l0 = model
                        .train_step(&tokens, &targets, &adam)
                        .map_err(|e| (1, e))?;
                    let mut l_last = l0;
                    for _ in 1..steps {
                        l_last = model
                            .train_step(&tokens, &targets, &adam)
                            .map_err(|e| (1, e))?;
                    }
                    writeln!(
                        std::io::stdout(),
                        "steps={steps} initial_loss={l0:.4} final_loss={l_last:.4}"
                    )
                    .map_err(|e| (2, e.to_string()))?;
                    Ok(())
                }
                "bitnet-bench" => {
                    let r = mn_ai::bitnet::benchmark_bitnet_vs_bf16(128, 256, 20)
                        .map_err(|e| (1, e))?;
                    writeln!(
                        std::io::stdout(),
                        "rows={} cols={} bf16_bytes={} ternary_4trit_bytes={} ternary_5trit_bytes={} compression={:.2}x bf16_ms={:.3} avx2_ternary_ms={:.3}",
                        r.rows, r.cols, r.bf16_bytes, r.ternary_4trit_bytes, r.ternary_5trit_bytes,
                        r.compression_vs_bf16_5trit, r.bf16_ms, r.ternary_avx2_ms
                    )
                    .map_err(|e| (2, e.to_string()))?;
                    Ok(())
                }
                "ddp-verify" => {
                    let inputs = [
                        vec![1.0f32, 2.0, 3.0, 4.0],
                        vec![2.0f32, 4.0, 6.0, 8.0],
                        vec![3.0f32, 6.0, 9.0, 12.0],
                        vec![4.0f32, 8.0, 12.0, 16.0],
                    ];
                    let comms = mn_ai::ddp::TcpRingCollective::spawn_ring(4).map_err(|e| (1, e))?;
                    let reducer = mn_ai::ddp::BucketedReducer::new(2);
                    let synced: Vec<Vec<f32>> = std::thread::scope(|s| {
                        let hs: Vec<_> = comms
                            .into_iter()
                            .zip(inputs.iter())
                            .map(|(mut comm, shard)| {
                                let red = &reducer;
                                s.spawn(move || {
                                    let mut ts = vec![shard.clone()];
                                    red.reduce_mean(&mut comm, &mut ts).unwrap();
                                    ts.remove(0)
                                })
                            })
                            .collect();
                        hs.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    let eq = synced.windows(2).all(|w| w[0] == w[1]);
                    writeln!(
                        std::io::stdout(),
                        "ranks=4 tcp_ring_allreduce_equal={eq} mean={:?}",
                        synced[0]
                    )
                    .map_err(|e| (2, e.to_string()))?;
                    if !eq {
                        return Err((1, "DDP gradient sync mismatch".into()));
                    }
                    Ok(())
                }
                _ => Err((2, usage.to_owned())),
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
        "self-update" if args.len() >= 2 => {
            let cand = Path::new(&args[1]);
            let mut dest = std::env::current_exe().map_err(|e| (2, e.to_string()))?;
            let mut idx = 2;
            while idx < args.len() {
                if args[idx] == "--dest" && idx + 1 < args.len() {
                    dest = Path::new(&args[idx + 1]).to_path_buf();
                    idx += 2;
                } else {
                    return Err((2, usage.to_owned()));
                }
            }
            let bytes = fs::read(cand).map_err(|e| (1, format!("E_IO: {e}")))?;
            if bytes.len() < 64 || !bytes.starts_with(b"\x7fELF") {
                return Err((1, "E_UPDATE: candidate is not a valid ELF64 binary".into()));
            }
            if let Some(parent) = dest.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| (1, format!("E_IO: {e}")))?;
                }
            }
            let tmp = dest.with_extension("mn_update_tmp");
            fs::write(&tmp, &bytes).map_err(|e| (1, format!("E_IO: {e}")))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755))
                    .map_err(|e| (1, format!("E_IO: {e}")))?;
            }
            fs::rename(&tmp, &dest).map_err(|e| {
                let _ = fs::remove_file(&tmp);
                (1, format!("E_IO: {e}"))
            })?;
            writeln!(std::io::stdout(), "UPDATED").map_err(|e| (2, e.to_string()))?;
            Ok(())
        }
        "repl" if args.len() == 1 => {
            use std::io::{BufRead, Write as _};
            let stdin = std::io::stdin();
            let mut lines = stdin.lock().lines();
            let mut defs = String::new();
            loop {
                eprint!("> ");
                let _ = std::io::stderr().flush();
                let Some(line) = lines.next() else { break };
                let Ok(line) = line else { break };
                let trimmed = line.trim();
                if trimmed == ".quit" || trimmed == ".exit" {
                    break;
                }
                if trimmed.is_empty() {
                    continue;
                }
                // function definitions accumulate; statements become print in main
                let candidate = if trimmed.starts_with("fn ")
                    || trimmed.starts_with("функц ")
                    || trimmed.starts_with("struct ")
                    || trimmed.starts_with("бүтэц ")
                    || trimmed.starts_with("enum ")
                    || trimmed.starts_with("тоочилт ")
                    || trimmed.starts_with("trait ")
                    || trimmed.starts_with("шинж ")
                    || trimmed.starts_with("impl ")
                    || trimmed.starts_with("хэрэгжүүлэх ")
                    || trimmed.starts_with("import ")
                    || trimmed.starts_with("импорт ")
                {
                    format!("{} \n{}", defs, trimmed)
                } else if trimmed.starts_with("let ")
                    || trimmed.starts_with("хувьсагч ")
                    || trimmed.starts_with("print(")
                    || trimmed.starts_with("хэвлэх(")
                {
                    format!("{} fn main() {{ {} }}", defs, trimmed)
                } else {
                    format!("{} fn main() {{ print({}); }}", defs, trimmed)
                };
                let parsed = frontend::parse(&candidate);
                let checked_res = match &parsed {
                    Ok(prog) => engine::validate(prog).map_err(|e| e.clone()),
                    Err(e) => Err(e.clone()),
                };
                match checked_res {
                    Ok(checked) => {
                        match checked.run() {
                            Ok(out) => {
                                print!("{out}");
                                let _ = std::io::stdout().flush();
                            }
                            Err(e) => eprintln!(
                                "{} {}",
                                e.code,
                                mn_core::diagnostics::render_detail(&e, &lang)
                            ),
                        }
                        if candidate != format!("{} fn main() {{ {} }}", defs, trimmed)
                            && !trimmed.starts_with("let ")
                            && !trimmed.starts_with("хувьсагч ")
                            && !trimmed.starts_with("print(")
                            && !trimmed.starts_with("хэвлэх(")
                        {
                            // definition-only input: keep defs
                            if trimmed.starts_with("fn ")
                                || trimmed.starts_with("функц ")
                                || trimmed.starts_with("struct ")
                                || trimmed.starts_with("бүтэц ")
                                || trimmed.starts_with("enum ")
                                || trimmed.starts_with("тоочилт ")
                                || trimmed.starts_with("trait ")
                                || trimmed.starts_with("шинж ")
                                || trimmed.starts_with("impl ")
                                || trimmed.starts_with("хэрэгжүүлэх ")
                                || trimmed.starts_with("import ")
                                || trimmed.starts_with("импорт ")
                            {
                                defs = format!("{} \n{}", defs, trimmed);
                            }
                        }
                    }
                    Err(e) => eprintln!(
                        "{} {}",
                        e.code,
                        mn_core::diagnostics::render_detail(&e, &lang)
                    ),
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
            if ((command == "check" && requested.is_dir() && entry.ends_with("src/lib.mn"))
                || (command == "build"
                    && matches!(
                        aot_kind,
                        mn_ir::aot::ArtifactKind::SharedLib | mn_ir::aot::ArtifactKind::StaticLib
                    )))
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
            if command == "build" {
                if let Some(ref fmt) = emit_ir {
                    let hir = mn_ir::lower_hir(&p);
                    let ssa = mn_ir::lower_ssa(&hir);
                    let tir = mn_ir::tir::lower_tir(&hir);
                    let report = mn_ir::verify_all(&ssa, &tir);
                    if !report.is_ok() {
                        let msg = report
                            .errors
                            .iter()
                            .map(|e| format!("E_IR[{}]: {}", e.pass, e.message))
                            .collect::<Vec<_>>()
                            .join("\n");
                        return Err((1, msg));
                    }
                    let text = match fmt.as_str() {
                        "hir" => mn_ir::emit_hir(&hir),
                        "ssa" => mn_ir::ssa::emit_ssa(&ssa),
                        "tir" => mn_ir::tir::emit_tir(&tir),
                        "llvm" => mn_ir::emit_llvm(&hir, mn_ir::TargetTriple::host(), None),
                        "mlir" => {
                            let m = mn_ir::emit_mlir(&hir, &tir);
                            mn_ir::verify_mlir_text(&m).map_err(|e| (1, format!("E_MLIR: {e}")))?;
                            m
                        }
                        _ => unreachable!(),
                    };
                    if let Some(out_path) = aot_out {
                        if let Some(parent) = out_path.parent() {
                            if !parent.as_os_str().is_empty() {
                                fs::create_dir_all(parent).map_err(|e| (2, e.to_string()))?;
                            }
                        }
                        fs::write(&out_path, &text).map_err(|e| (2, e.to_string()))?;
                    } else {
                        std::io::stdout()
                            .write_all(text.as_bytes())
                            .map_err(|e| (2, e.to_string()))?;
                    }
                    return Ok(());
                }
                if aot_release {
                    let hir = mn_ir::lower_hir(&p);
                    let ssa = mn_ir::lower_ssa(&hir);
                    let tir = mn_ir::tir::lower_tir(&hir);
                    let report = mn_ir::verify_all(&ssa, &tir);
                    if !report.is_ok() {
                        let msg = report
                            .errors
                            .iter()
                            .map(|e| format!("E_IR[{}]: {}", e.pass, e.message))
                            .collect::<Vec<_>>()
                            .join("\n");
                        return Err((1, msg));
                    }
                    let out_path = aot_out.unwrap_or_else(|| match aot_kind {
                        mn_ir::aot::ArtifactKind::Executable => entry.with_extension(""),
                        mn_ir::aot::ArtifactKind::StaticLib => entry.with_extension("a"),
                        mn_ir::aot::ArtifactKind::SharedLib => entry.with_extension("so"),
                    });
                    let src_name = entry
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("main.mn");
                    let opts = mn_ir::aot::AotOptions {
                        kind: aot_kind,
                        debug_info: aot_debug,
                        link_libs: aot_link_libs,
                        link_dirs: aot_link_dirs,
                        ..Default::default()
                    };
                    mn_ir::aot::build_aot(&hir, src_name, &out_path, &opts)
                        .map_err(|e| (1, format!("E_AOT: {e}")))?;
                    return Ok(());
                }
            }
            if command == "run" && jit {
                let hir = mn_ir::lower_hir(&p);
                let res = mn_ir::jit::run_jit(&checked, &hir, Some(&directory.join(".mn-cache")))
                    .map_err(|e| (1, format!("E_JIT: {e}")))?;
                std::io::stdout()
                    .write_all(res.output.as_bytes())
                    .map_err(|e| (2, e.to_string()))?;
                return Ok(());
            }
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
        "pkg" => ecosystem::run_pkg(&args),
        "lint" => ecosystem::run_lint(&args),
        "doc" => ecosystem::run_doc(&args),
        "bench" => ecosystem::run_bench(&args),
        "profile" => ecosystem::run_profile(&args),
        "release" => ecosystem::run_release(&args),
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
