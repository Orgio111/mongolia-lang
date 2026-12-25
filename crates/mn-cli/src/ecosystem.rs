#![forbid(unsafe_code)]
//! Phase 5 ecosystem CLI subcommands:
//! `mn pkg`, `mn lint`, `mn doc`, `mn bench`, `mn profile`, and `mn release`.

use mn_core::{
    crypto::{ed25519_pubkey, ed25519_sign, ed25519_verify, hex_decode, hex_encode, sha256_hex},
    engine,
    frontend::{self, Expr, ExprKind, Stmt},
};
use mn_pkg::{
    pkg_add, pkg_build, pkg_init, pkg_publish_local, pkg_remove, pkg_update, pkg_verify, DepSpec,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

fn arg_str(args: &[OsString], idx: usize) -> Result<String, (u8, String)> {
    args.get(idx)
        .and_then(|s| s.to_str())
        .map(ToOwned::to_owned)
        .ok_or_else(|| {
            (
                2,
                format!("missing or non-UTF-8 argument at position {idx}"),
            )
        })
}

fn flag_val(args: &[OsString], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .and_then(|w| w[1].to_str().map(ToOwned::to_owned))
}

fn has_flag(args: &[OsString], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn load_hex_or_file(val: &str) -> Result<String, (u8, String)> {
    let p = Path::new(val);
    if p.is_file() {
        fs::read_to_string(p)
            .map(|s| s.trim().to_owned())
            .map_err(|e| (2, format!("cannot read {val}: {e}")))
    } else {
        Ok(val.trim().to_owned())
    }
}

fn collect_mn_files(target: &Path) -> Result<Vec<PathBuf>, (u8, String)> {
    let mut files = Vec::new();
    if target.is_file() {
        files.push(target.to_path_buf());
        return Ok(files);
    }
    if !target.is_dir() {
        return Err((2, format!("path not found: {}", target.display())));
    }
    let mut stack = vec![target.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let rd = fs::read_dir(&dir).map_err(|e| (2, format!("read_dir {}: {e}", dir.display())))?;
        for ent in rd {
            let ent = ent.map_err(|e| (2, e.to_string()))?;
            let p = ent.path();
            let nm = ent.file_name().to_string_lossy().into_owned();
            if nm.starts_with('.') || nm == "target" {
                continue;
            }
            if p.is_dir() {
                stack.push(p);
            } else if nm.ends_with(".mn") {
                files.push(p);
            }
        }
    }
    files.sort();
    Ok(files)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

// ============================================================================
// mn pkg
// ============================================================================

pub fn run_pkg(args: &[OsString]) -> Result<(), (u8, String)> {
    let sub = args.get(1).and_then(|s| s.to_str()).unwrap_or("");
    let dir = flag_val(args, "--dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let registry = flag_val(args, "--registry").map(PathBuf::from);
    match sub {
        "init" => {
            let target = args
                .get(2)
                .and_then(|s| s.to_str())
                .filter(|s| !s.starts_with('-'))
                .map(PathBuf::from)
                .unwrap_or_else(|| dir.clone());
            let name = flag_val(args, "--name").unwrap_or_else(|| {
                target
                    .file_name()
                    .and_then(|n| n.to_str())
                    .filter(|s| !s.is_empty() && *s != ".")
                    .unwrap_or("app")
                    .to_owned()
            });
            pkg_init(&target, &name).map_err(|e| (1, e))?;
            println!("Initialized package '{name}' in {}", target.display());
            Ok(())
        }
        "add" => {
            let name = arg_str(args, 2)?;
            let spec = if let Some(p) = flag_val(args, "--path") {
                DepSpec::Path { path: p }
            } else if let Some(g) = flag_val(args, "--git") {
                DepSpec::Git {
                    git: g,
                    rev: flag_val(args, "--rev"),
                }
            } else {
                DepSpec::Registry {
                    version: flag_val(args, "--version").unwrap_or_else(|| "^0.1.0".into()),
                    registry: flag_val(args, "--registry"),
                }
            };
            pkg_add(&dir, &name, spec).map_err(|e| (1, e))?;
            println!("Added dependency '{name}'");
            Ok(())
        }
        "remove" => {
            let name = arg_str(args, 2)?;
            let removed = pkg_remove(&dir, &name).map_err(|e| (1, e))?;
            println!("{}", if removed { "removed" } else { "not found" });
            Ok(())
        }
        "update" => {
            let lock = pkg_update(&dir, registry.as_deref()).map_err(|e| (1, e))?;
            println!("Locked {} package(s) in mn.lock", lock.packages.len());
            Ok(())
        }
        "build" => {
            let ws = has_flag(args, "--workspace");
            let outs = pkg_build(&dir, registry.as_deref(), ws).map_err(|e| (1, e))?;
            for p in outs {
                println!("built {}", p.display());
            }
            Ok(())
        }
        "publish" => {
            let reg_dir = flag_val(args, "--local")
                .map(PathBuf::from)
                .ok_or_else(|| (2, "mn pkg publish requires --local REGISTRY_DIR".into()))?;
            let seed = match flag_val(args, "--sign") {
                Some(v) => Some(load_hex_or_file(&v)?),
                None => None,
            };
            let entry = pkg_publish_local(&dir, &reg_dir, seed.as_deref()).map_err(|e| (1, e))?;
            println!(
                "published {}@{} sha256={} signed={}",
                entry.name,
                entry.version,
                entry.sha256,
                entry.signature.is_some()
            );
            Ok(())
        }
        "verify" => {
            let pk = match flag_val(args, "--pubkey") {
                Some(v) => Some(load_hex_or_file(&v)?),
                None => None,
            };
            let count = pkg_verify(&dir, registry.as_deref(), pk.as_deref()).map_err(|e| (1, e))?;
            println!("VERIFIED {count} locked package(s)");
            Ok(())
        }
        _ => Err((
            2,
            "usage: mn pkg init|add|remove|update|build|publish --local DIR|verify".into(),
        )),
    }
}

// ============================================================================
// mn lint
// ============================================================================

struct LintItem {
    file: String,
    level: &'static str,
    code: &'static str,
    message: String,
}

fn collect_used_vars(expr: &Expr, used: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Var(name) => {
            used.insert(name.clone());
        }
        ExprKind::Neg(a) | ExprKind::Not(a) | ExprKind::Cast(_, a) | ExprKind::Move(a) => {
            collect_used_vars(a, used)
        }
        ExprKind::Binary(_, a, b) => {
            collect_used_vars(a, used);
            collect_used_vars(b, used);
        }
        ExprKind::Call(_, args) | ExprKind::Builtin(_, args) | ExprKind::Data(_, _, args) => {
            for a in args {
                collect_used_vars(a, used);
            }
        }
        ExprKind::Tensor(rows) => {
            for r in rows {
                for x in r {
                    collect_used_vars(x, used);
                }
            }
        }
        ExprKind::Match(e, _) => collect_used_vars(e, used),
        ExprKind::MatchValue(e, arms) => {
            collect_used_vars(e, used);
            for arm in arms {
                collect_used_vars(&arm.body, used);
            }
        }
        ExprKind::MatchBits(e, arms) => {
            collect_used_vars(e, used);
            for arm in arms {
                collect_used_vars(&arm.body, used);
            }
        }
        _ => {}
    }
}

fn lint_stmts(
    stmts: &[Stmt],
    file: &str,
    declared: &mut Vec<String>,
    used: &mut BTreeSet<String>,
    items: &mut Vec<LintItem>,
) {
    let mut terminated = false;
    for s in stmts {
        if terminated {
            items.push(LintItem {
                file: file.to_owned(),
                level: "warning",
                code: "W_UNREACHABLE",
                message: "unreachable statement after control-flow exit".into(),
            });
            break;
        }
        match s {
            Stmt::Let(n, _, e)
            | Stmt::MutLet(n, _, e)
            | Stmt::PlacedLet {
                name: n, expr: e, ..
            } => {
                collect_used_vars(e, used);
                declared.push(n.clone());
            }
            Stmt::Assign(n, e, _) => {
                used.insert(n.clone());
                collect_used_vars(e, used);
            }
            Stmt::Expr(e) => collect_used_vars(e, used),
            Stmt::Return(opt) => {
                if let Some(e) = opt {
                    collect_used_vars(e, used);
                }
                terminated = true;
            }
            Stmt::Break(_) | Stmt::Continue(_) => terminated = true,
            Stmt::If {
                condition,
                then_body,
                else_body,
                ..
            } => {
                collect_used_vars(condition, used);
                if then_body.is_empty() {
                    items.push(LintItem {
                        file: file.to_owned(),
                        level: "warning",
                        code: "W_EMPTY_BLOCK",
                        message: "empty `if` branch".into(),
                    });
                }
                lint_stmts(then_body, file, declared, used, items);
                if let Some(eb) = else_body {
                    lint_stmts(eb, file, declared, used, items);
                }
            }
            Stmt::While {
                condition, body, ..
            } => {
                collect_used_vars(condition, used);
                if body.is_empty() {
                    items.push(LintItem {
                        file: file.to_owned(),
                        level: "warning",
                        code: "W_EMPTY_BLOCK",
                        message: "empty `while` loop body".into(),
                    });
                }
                lint_stmts(body, file, declared, used, items);
            }
            _ => {}
        }
    }
}

pub fn run_lint(args: &[OsString]) -> Result<(), (u8, String)> {
    let target = args
        .get(1)
        .filter(|a| !a.to_str().is_some_and(|s| s.starts_with('-')))
        .map(PathBuf::from)
        .ok_or_else(|| (2, "usage: mn lint FILE_OR_DIR [--json]".into()))?;
    let json_mode = has_flag(args, "--json");
    let files = collect_mn_files(&target)?;
    let mut items = Vec::new();
    let mut has_error = false;

    for f in files {
        let fname = f.display().to_string();
        let src = match fs::read_to_string(&f) {
            Ok(s) => s,
            Err(e) => {
                has_error = true;
                items.push(LintItem {
                    file: fname,
                    level: "error",
                    code: "E_IO",
                    message: e.to_string(),
                });
                continue;
            }
        };
        let prog = match frontend::parse(&src) {
            Ok(p) => p,
            Err(e) => {
                has_error = true;
                items.push(LintItem {
                    file: fname,
                    level: "error",
                    code: e.code,
                    message: e.detail,
                });
                continue;
            }
        };
        if let Err(e) = engine::check(&prog) {
            has_error = true;
            items.push(LintItem {
                file: fname,
                level: "error",
                code: e.code,
                message: e.detail,
            });
            continue;
        }
        // Contract interval verification
        let rep = mn_verify::verify_program(&prog);
        for viol in rep.violations {
            items.push(LintItem {
                file: fname.clone(),
                level: "warning",
                code: viol.code,
                message: viol.detail,
            });
        }
        for func in &prog {
            let mut declared = Vec::new();
            let mut used = BTreeSet::new();
            lint_stmts(&func.body, &fname, &mut declared, &mut used, &mut items);
            for v in declared {
                if !v.starts_with('_') && !used.contains(&v) {
                    items.push(LintItem {
                        file: fname.clone(),
                        level: "warning",
                        code: "W_UNUSED_VAR",
                        message: format!("unused local binding '{v}' in '{}'", func.name),
                    });
                }
            }
        }
    }

    if json_mode {
        let arr: Vec<String> = items
            .iter()
            .map(|i| {
                format!(
                    "{{\"file\":\"{}\",\"level\":\"{}\",\"code\":\"{}\",\"message\":\"{}\"}}",
                    json_escape(&i.file),
                    i.level,
                    i.code,
                    json_escape(&i.message)
                )
            })
            .collect();
        println!(
            "{{\"ok\":{},\"diagnostics\":[{}]}}",
            if has_error { "false" } else { "true" },
            arr.join(",")
        );
    } else {
        for i in &items {
            println!("{} [{}] {}: {}", i.file, i.code, i.level, i.message);
        }
        if items.is_empty() {
            println!("lint: ok (0 warnings, 0 errors)");
        }
    }
    if has_error {
        Err((1, String::new()))
    } else {
        Ok(())
    }
}

// ============================================================================
// mn doc
// ============================================================================

struct DocEntry {
    file: String,
    kind: String,
    signature: String,
    doc: String,
}

pub fn run_doc(args: &[OsString]) -> Result<(), (u8, String)> {
    let target = args
        .get(1)
        .filter(|a| !a.to_str().is_some_and(|s| s.starts_with('-')))
        .map(PathBuf::from)
        .ok_or_else(|| {
            (
                2,
                "usage: mn doc FILE_OR_DIR [--format md|html] [-o OUT]".into(),
            )
        })?;
    let format = flag_val(args, "--format").unwrap_or_else(|| "md".into());
    let out_opt = flag_val(args, "-o").map(PathBuf::from);
    let files = collect_mn_files(&target)?;
    let mut entries = Vec::new();

    for f in files {
        let fname = f.display().to_string();
        let src = fs::read_to_string(&f).map_err(|e| (2, e.to_string()))?;
        let mut pending_doc: Vec<String> = Vec::new();
        for raw in src.lines() {
            let l = raw.trim();
            if let Some(d) = l.strip_prefix("///") {
                pending_doc.push(d.trim().to_owned());
                continue;
            }
            if let Some(d) = l.strip_prefix("//") {
                pending_doc.push(d.trim().to_owned());
                continue;
            }
            if l.is_empty() {
                pending_doc.clear();
                continue;
            }
            let kind = if l.starts_with("pub fn ")
                || l.starts_with("fn ")
                || l.starts_with("нийтийн функц ")
                || l.starts_with("функц ")
            {
                Some("fn")
            } else if l.starts_with("struct ") || l.starts_with("бүтэц ") {
                Some("struct")
            } else if l.starts_with("enum ") || l.starts_with("тоочилт ") {
                Some("enum")
            } else if l.starts_with("trait ") || l.starts_with("шинж ") {
                Some("trait")
            } else {
                None
            };
            if let Some(k) = kind {
                let sig = l.split('{').next().unwrap_or(l).trim().to_owned();
                entries.push(DocEntry {
                    file: fname.clone(),
                    kind: k.to_owned(),
                    signature: sig,
                    doc: pending_doc.join(" "),
                });
            }
            pending_doc.clear();
        }
    }

    let rendered = match format.as_str() {
        "md" | "markdown" => {
            let mut s = String::from("# Mongolia (`.mn`) API Documentation\n\n");
            for e in &entries {
                s.push_str(&format!("## `{}` ({})\n\n", e.signature, e.kind));
                s.push_str(&format!("Source: `{}`\n\n", e.file));
                if !e.doc.is_empty() {
                    s.push_str(&format!("{}\n\n", e.doc));
                }
            }
            s
        }
        "html" => {
            let mut s = String::from("<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>Mongolia API Docs</title><style>body{font-family:sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;background:#0f172a;color:#e2e8f0}code{background:#1e293b;padding:2px 6px;border-radius:4px}section{border-bottom:1px solid #334155;padding:1rem 0}</style></head><body><h1>Mongolia (`.mn`) API Documentation</h1>");
            for e in &entries {
                let sig = e.signature.replace('<', "&lt;").replace('>', "&gt;");
                let doc = e.doc.replace('<', "&lt;").replace('>', "&gt;");
                s.push_str(&format!(
                    "<section><h2><code>{sig}</code> <small>({})</small></h2><p><em>{}</em></p><p>{doc}</p></section>",
                    e.kind, e.file
                ));
            }
            s.push_str("</body></html>\n");
            s
        }
        _ => return Err((2, "--format must be md or html".into())),
    };

    if let Some(out) = out_opt {
        if out.is_dir() || out.to_string_lossy().ends_with('/') {
            fs::create_dir_all(&out).map_err(|e| (2, e.to_string()))?;
            let fname = if format == "html" {
                "index.html"
            } else {
                "API.md"
            };
            fs::write(out.join(fname), rendered).map_err(|e| (2, e.to_string()))?;
        } else {
            if let Some(parent) = out.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| (2, e.to_string()))?;
                }
            }
            fs::write(&out, rendered).map_err(|e| (2, e.to_string()))?;
        }
    } else {
        std::io::stdout()
            .write_all(rendered.as_bytes())
            .map_err(|e| (2, e.to_string()))?;
    }
    Ok(())
}

// ============================================================================
// mn bench & mn profile
// ============================================================================

pub fn run_bench(args: &[OsString]) -> Result<(), (u8, String)> {
    let iters: usize = flag_val(args, "--iters")
        .and_then(|s| s.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(20);
    let json_mode = has_flag(args, "--json");
    let file_opt = args
        .get(1)
        .and_then(|s| s.to_str())
        .filter(|s| !s.starts_with('-'))
        .map(PathBuf::from);

    if let Some(file) = file_opt {
        let src = fs::read_to_string(&file).map_err(|e| (2, e.to_string()))?;
        let prog = frontend::parse(&src).map_err(|e| (1, format!("{}: {}", e.code, e.detail)))?;
        let img = engine::validate(&prog)
            .and_then(|v| v.mir()?.compile(true))
            .map_err(|e| (1, format!("{}: {}", e.code, e.detail)))?;
        for _ in 0..2 {
            let _ = img
                .run()
                .map_err(|e| (1, format!("{}: {}", e.code, e.detail)))?;
        }
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = img
                .run()
                .map_err(|e| (1, format!("{}: {}", e.code, e.detail)))?;
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let min_ms = samples.iter().copied().fold(f64::INFINITY, f64::min);
        let mean_ms = samples.iter().sum::<f64>() / iters as f64;
        let ops = 1000.0 / mean_ms.max(1e-9);
        if json_mode {
            println!(
                "{{\"file\":\"{}\",\"iters\":{iters},\"min_ms\":{min_ms:.4},\"mean_ms\":{mean_ms:.4},\"ops_per_sec\":{ops:.2}}}",
                json_escape(&file.display().to_string())
            );
        } else {
            println!(
                "bench {}: iters={iters} min={min_ms:.4}ms mean={mean_ms:.4}ms ops/s={ops:.2}",
                file.display()
            );
        }
        return Ok(());
    }

    let b = mn_ai::bitnet::benchmark_bitnet_vs_bf16(128, 256, iters).map_err(|e| (1, e))?;
    if json_mode {
        println!(
            "{{\"suite\":\"bitnet_1.58_128x256\",\"iters\":{iters},\"bf16_bytes\":{},\"ternary_5trit_bytes\":{},\"compression\":{:.2},\"bf16_ms\":{:.4},\"avx2_ternary_ms\":{:.4}}}",
            b.bf16_bytes, b.ternary_5trit_bytes, b.compression_vs_bf16_5trit, b.bf16_ms, b.ternary_avx2_ms
        );
    } else {
        println!(
            "bench builtin(bitnet 128x256 iters={iters}): compression={:.2}x bf16={:.4}ms avx2_ternary={:.4}ms",
            b.compression_vs_bf16_5trit, b.bf16_ms, b.ternary_avx2_ms
        );
    }
    Ok(())
}

pub fn run_profile(args: &[OsString]) -> Result<(), (u8, String)> {
    let file = args
        .get(1)
        .filter(|a| !a.to_str().is_some_and(|s| s.starts_with('-')))
        .map(PathBuf::from)
        .ok_or_else(|| (2, "usage: mn profile FILE [--json]".into()))?;
    let json_mode = has_flag(args, "--json");
    let src = fs::read_to_string(&file).map_err(|e| (2, e.to_string()))?;

    let t0 = Instant::now();
    let _toks = frontend::lex(&src).map_err(|e| (1, format!("{}: {}", e.code, e.detail)))?;
    let lex_us = t0.elapsed().as_micros();

    let t1 = Instant::now();
    let prog = frontend::parse(&src).map_err(|e| (1, format!("{}: {}", e.code, e.detail)))?;
    let parse_us = t1.elapsed().as_micros();
    let fn_count = prog.len();

    let t2 = Instant::now();
    let checked = engine::validate(&prog).map_err(|e| (1, format!("{}: {}", e.code, e.detail)))?;
    let typecheck_us = t2.elapsed().as_micros();

    let t3 = Instant::now();
    let _hir = mn_ir::lower_hir(&prog);
    let ir_lower_us = t3.elapsed().as_micros();

    let t4 = Instant::now();
    let img = checked
        .mir()
        .and_then(|m| m.compile(true))
        .map_err(|e| (1, format!("{}: {}", e.code, e.detail)))?;
    let mnbc_bytes = img
        .encode()
        .map_err(|e| (1, format!("{}: {}", e.code, e.detail)))?
        .len();
    let compile_us = t4.elapsed().as_micros();

    let t5 = Instant::now();
    let _ = img
        .run()
        .map_err(|e| (1, format!("{}: {}", e.code, e.detail)))?;
    let exec_us = t5.elapsed().as_micros();

    if json_mode {
        println!(
            "{{\"file\":\"{}\",\"functions\":{fn_count},\"mnbc_bytes\":{mnbc_bytes},\"lex_us\":{lex_us},\"parse_us\":{parse_us},\"typecheck_us\":{typecheck_us},\"ir_lower_us\":{ir_lower_us},\"compile_mnbc_us\":{compile_us},\"exec_vm_us\":{exec_us}}}",
            json_escape(&file.display().to_string())
        );
    } else {
        println!(
            "profile {} (fns={fn_count}, mnbc={mnbc_bytes}B): lex={lex_us}us parse={parse_us}us check={typecheck_us}us ir={ir_lower_us}us compile={compile_us}us vm={exec_us}us",
            file.display()
        );
    }
    Ok(())
}

// ============================================================================
// mn release (keygen, sign, verify, sbom)
// ============================================================================

fn os_seed_32() -> Result<[u8; 32], (u8, String)> {
    let mut seed = [0u8; 32];
    if let Ok(mut f) = fs::File::open("/dev/urandom") {
        f.read_exact(&mut seed)
            .map_err(|e| (1, format!("urandom read failed: {e}")))?;
        return Ok(seed);
    }
    Err((1, "OS entropy device /dev/urandom unavailable".into()))
}

fn parse_cargo_lock_packages(lock_text: &str) -> Vec<BTreeMap<String, String>> {
    let mut pkgs = Vec::new();
    let mut cur: Option<BTreeMap<String, String>> = None;
    for raw in lock_text.lines() {
        let l = raw.trim();
        if l == "[[package]]" {
            if let Some(m) = cur.take() {
                pkgs.push(m);
            }
            cur = Some(BTreeMap::new());
            continue;
        }
        if let Some(m) = cur.as_mut() {
            if let Some((k, v)) = l.split_once('=') {
                let val = v.trim().trim_matches('"').to_owned();
                m.insert(k.trim().to_owned(), val);
            }
        }
    }
    if let Some(m) = cur {
        pkgs.push(m);
    }
    pkgs
}

pub fn run_release(args: &[OsString]) -> Result<(), (u8, String)> {
    let sub = args.get(1).and_then(|s| s.to_str()).unwrap_or("");
    match sub {
        "keygen" => {
            let prefix = flag_val(args, "--out").unwrap_or_else(|| "mn-release".into());
            let seed = os_seed_32()?;
            let pk = ed25519_pubkey(&seed);
            let key_path = format!("{prefix}.key");
            let pub_path = format!("{prefix}.pub");
            fs::write(&key_path, format!("{}\n", hex_encode(&seed)))
                .map_err(|e| (2, format!("write {key_path}: {e}")))?;
            fs::write(&pub_path, format!("{}\n", hex_encode(&pk)))
                .map_err(|e| (2, format!("write {pub_path}: {e}")))?;
            println!("{}", hex_encode(&pk));
            Ok(())
        }
        "sign" => {
            let file = PathBuf::from(arg_str(args, 2)?);
            let key_arg = flag_val(args, "--key")
                .ok_or_else(|| (2, "mn release sign FILE --key SEED_HEX_OR_FILE".into()))?;
            let seed_hex = load_hex_or_file(&key_arg)?;
            let seed: [u8; 32] = hex_decode(&seed_hex)
                .map_err(|e| (2, e))?
                .try_into()
                .map_err(|_| (2, "Ed25519 seed must be 32 bytes".to_owned()))?;
            let data = fs::read(&file).map_err(|e| (2, e.to_string()))?;
            let sig = ed25519_sign(&seed, &data);
            let out = flag_val(args, "--out")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(format!("{}.sig", file.display())));
            fs::write(&out, format!("{}\n", hex_encode(&sig))).map_err(|e| (2, e.to_string()))?;
            println!("signed {}", out.display());
            Ok(())
        }
        "verify" => {
            let file = PathBuf::from(arg_str(args, 2)?);
            let sig_arg = flag_val(args, "--sig").ok_or_else(|| {
                (
                    2,
                    "mn release verify FILE --sig SIG_FILE --pubkey PUB".into(),
                )
            })?;
            let pk_arg = flag_val(args, "--pubkey").ok_or_else(|| {
                (
                    2,
                    "mn release verify FILE --sig SIG_FILE --pubkey PUB".into(),
                )
            })?;
            let data = fs::read(&file).map_err(|e| (2, e.to_string()))?;
            let sig_hex = load_hex_or_file(&sig_arg)?;
            let pk_hex = load_hex_or_file(&pk_arg)?;
            let pk: [u8; 32] = hex_decode(&pk_hex)
                .map_err(|e| (1, e))?
                .try_into()
                .map_err(|_| (1, "Ed25519 public key must be 32 bytes".to_owned()))?;
            let sig: [u8; 64] = hex_decode(&sig_hex)
                .map_err(|e| (1, e))?
                .try_into()
                .map_err(|_| (1, "Ed25519 signature must be 64 bytes".to_owned()))?;
            if !ed25519_verify(&pk, &data, &sig) {
                return Err((1, "SIGNATURE VERIFICATION FAILED".into()));
            }
            if has_flag(args, "--external") {
                let has_ms = Command::new("minisign").arg("-v").output().is_ok();
                let has_cs = Command::new("cosign").arg("version").output().is_ok();
                println!("VERIFIED (ed25519; external minisign={has_ms} cosign={has_cs})");
            } else {
                println!("VERIFIED");
            }
            Ok(())
        }
        "sbom" => {
            let fmt = flag_val(args, "--format").unwrap_or_else(|| "spdx".into());
            let out_opt = flag_val(args, "-o").map(PathBuf::from);
            let content = match fmt.as_str() {
                "spdx" => {
                    if Path::new("release/SBOM.spdx.json").is_file() {
                        fs::read_to_string("release/SBOM.spdx.json")
                            .map_err(|e| (1, e.to_string()))?
                    } else {
                        let ver = env!("CARGO_PKG_VERSION");
                        format!(
                            "{{\n  \"spdxVersion\": \"SPDX-2.3\",\n  \"dataLicense\": \"CC0-1.0\",\n  \"SPDXID\": \"SPDXRef-DOCUMENT\",\n  \"name\": \"mn-{ver}\",\n  \"packages\": []\n}}\n"
                        )
                    }
                }
                "cyclonedx" => {
                    let lock_bytes = fs::read("Cargo.lock")
                        .map_err(|e| (1, format!("cannot read Cargo.lock: {e}")))?;
                    let lock_hash = sha256_hex(&lock_bytes);
                    let lock_text = String::from_utf8_lossy(&lock_bytes);
                    let pkgs = parse_cargo_lock_packages(&lock_text);
                    let mut comps = Vec::new();
                    for p in pkgs {
                        let name = p.get("name").cloned().unwrap_or_default();
                        let version = p.get("version").cloned().unwrap_or_default();
                        let hash_part = match p.get("checksum") {
                            Some(h) => {
                                format!(",\"hashes\":[{{\"alg\":\"SHA-256\",\"content\":\"{h}\"}}]")
                            }
                            None => String::new(),
                        };
                        comps.push(format!(
                            "    {{\"type\":\"library\",\"name\":\"{}\",\"version\":\"{}\",\"purl\":\"pkg:cargo/{name}@{version}\"{hash_part}}}",
                            json_escape(&name),
                            json_escape(&version)
                        ));
                    }
                    let ver = env!("CARGO_PKG_VERSION");
                    format!(
                        "{{\n  \"bomFormat\": \"CycloneDX\",\n  \"specVersion\": \"1.5\",\n  \"serialNumber\": \"urn:uuid:00000000-0000-4000-8000-{}\",\n  \"version\": 1,\n  \"metadata\": {{\"component\": {{\"type\": \"application\", \"name\": \"mongolia-lang\", \"version\": \"{ver}\"}}, \"properties\": [{{\"name\": \"mn:cargo_lock_sha256\", \"value\": \"{lock_hash}\"}}]}},\n  \"components\": [\n{}\n  ]\n}}\n",
                        &lock_hash[..12],
                        comps.join(",\n")
                    )
                }
                "slsa" => {
                    let subj_file = flag_val(args, "--subject");
                    let subjects = if let Some(sf) = subj_file {
                        let bytes = fs::read(&sf).map_err(|e| (1, format!("read {sf}: {e}")))?;
                        let digest = sha256_hex(&bytes);
                        format!(
                            "[{{\"name\":\"{}\",\"digest\":{{\"sha256\":\"{digest}\"}}}}]",
                            json_escape(&sf)
                        )
                    } else {
                        "[]".to_owned()
                    };
                    let ver = env!("CARGO_PKG_VERSION");
                    format!(
                        "{{\n  \"_type\": \"https://in-toto.io/Statement/v1\",\n  \"subject\": {subjects},\n  \"predicateType\": \"https://slsa.dev/provenance/v1\",\n  \"predicate\": {{\n    \"buildDefinition\": {{\n      \"buildType\": \"https://mongolia-lang.org/build/reproducible/v1\",\n      \"externalParameters\": {{\"version\": \"{ver}\", \"profile\": \"release\"}}\n    }},\n    \"runDetails\": {{\n      \"builder\": {{\"id\": \"https://mongolia-lang.org/builders/local-clean-room/v1\"}}\n    }}\n  }}\n}}\n"
                    )
                }
                _ => return Err((2, "--format must be spdx, cyclonedx, or slsa".into())),
            };
            if let Some(out) = out_opt {
                if let Some(parent) = out.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent).map_err(|e| (2, e.to_string()))?;
                    }
                }
                fs::write(&out, content).map_err(|e| (2, e.to_string()))?;
            } else {
                std::io::stdout()
                    .write_all(content.as_bytes())
                    .map_err(|e| (2, e.to_string()))?;
            }
            Ok(())
        }
        _ => Err((2, "usage: mn release keygen|sign|verify|sbom".into())),
    }
}
