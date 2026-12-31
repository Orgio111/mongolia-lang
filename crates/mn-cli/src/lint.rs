//! `mn lint` — Static linter for Mongolia source files (unused bindings,
//! trailing whitespace / tab indentation, unverified `TensorDyn`, missing `pub fn` return types).

use mn_core::frontend::{self, TokenKind};
use std::{
    collections::HashMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

struct Finding {
    file: String,
    line: usize,
    code: &'static str,
    severity: &'static str,
    message: String,
}

fn collect_mn_files(target: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    if target.is_file() {
        out.push(target.to_path_buf());
        return Ok(());
    }
    if target.is_dir() {
        for entry in fs::read_dir(target).map_err(|e| e.to_string())?.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let nm = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if !matches!(nm, "target" | ".git" | ".mn-cache") {
                    collect_mn_files(&p, out)?;
                }
            } else if p.extension().and_then(|e| e.to_str()) == Some("mn") {
                out.push(p);
            }
        }
        out.sort();
        return Ok(());
    }
    Err(format!("path not found: {}", target.display()))
}

fn lint_file(path: &Path, out: &mut Vec<Finding>) {
    let Ok(src) = fs::read_to_string(path) else {
        return;
    };
    let file = path.to_string_lossy().into_owned();
    for (idx, line) in src.lines().enumerate() {
        if line.ends_with(' ') || line.ends_with('\t') {
            out.push(Finding {
                file: file.clone(),
                line: idx + 1,
                code: "L_TRAILING_WS",
                severity: "warning",
                message: "trailing whitespace".into(),
            });
        }
        if line.starts_with('\t') {
            out.push(Finding {
                file: file.clone(),
                line: idx + 1,
                code: "L_TAB_INDENT",
                severity: "warning",
                message: "prefer spaces over tab indentation".into(),
            });
        }
        if line.contains("TensorDyn") {
            out.push(Finding {
                file: file.clone(),
                line: idx + 1,
                code: "L_DYNAMIC_SHAPE",
                severity: "info",
                message: "TensorDyn shape is checked at runtime; consider static Tensor<T,[M,N]>"
                    .into(),
            });
        }
    }
    let Ok(tokens) = frontend::lex(&src) else {
        return;
    };
    let mut counts: HashMap<String, usize> = HashMap::new();
    for t in &tokens {
        if let TokenKind::Word(w) = &t.kind {
            *counts.entry(w.clone()).or_insert(0) += 1;
        }
    }
    let line_of = |byte: usize| {
        src.get(..byte.min(src.len()))
            .unwrap_or("")
            .bytes()
            .filter(|&b| b == b'\n')
            .count()
            + 1
    };
    for i in 0..tokens.len() {
        // Unused `let x` bindings (ignoring `_`-prefixed).
        if matches!(&tokens[i].kind, TokenKind::Word(k) if k == "let") {
            let mut j = i + 1;
            if matches!(tokens.get(j).map(|t| &t.kind), Some(TokenKind::Word(k)) if k == "mut") {
                j += 1;
            }
            if let Some(tok) = tokens.get(j) {
                if let TokenKind::Word(name) = &tok.kind {
                    if !name.starts_with('_') && counts.get(name).copied().unwrap_or(0) <= 1 {
                        out.push(Finding {
                            file: file.clone(),
                            line: line_of(tok.span.start),
                            code: "L_UNUSED_VAR",
                            severity: "warning",
                            message: format!("unused local binding `{name}`"),
                        });
                    }
                }
            }
        }
        // `pub fn` missing explicit return type arrow before `{`.
        if matches!(&tokens[i].kind, TokenKind::Word(k) if k == "pub")
            && matches!(tokens.get(i + 1).map(|t| &t.kind), Some(TokenKind::Word(k)) if k == "fn")
        {
            let mut j = i + 2;
            let mut saw_arrow = false;
            while j < tokens.len() && tokens[j].kind != TokenKind::Symbol('{') {
                if tokens[j].kind == TokenKind::Arrow {
                    saw_arrow = true;
                }
                j += 1;
            }
            if !saw_arrow {
                let name = tokens
                    .get(i + 2)
                    .map(|t| &src[t.span.start.min(src.len())..t.span.end.min(src.len())])
                    .unwrap_or("fn");
                out.push(Finding {
                    file: file.clone(),
                    line: line_of(tokens[i].span.start),
                    code: "L_PUB_RETURN_TYPE",
                    severity: "info",
                    message: format!("pub fn `{name}` omits explicit return type"),
                });
            }
        }
    }
}

fn json_esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

pub fn run(args: &[String]) -> Result<(), (u8, String)> {
    let mut target = None;
    let mut json = false;
    let mut deny_warnings = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                let _ = writeln!(
                    std::io::stdout(),
                    "mn lint FILE_OR_DIR [--format=text|json] [--deny-warnings]"
                );
                return Ok(());
            }
            "--format=json" => {
                json = true;
                i += 1;
            }
            "--format=text" => {
                json = false;
                i += 1;
            }
            "--format" if i + 1 < args.len() => {
                json = args[i + 1] == "json";
                i += 2;
            }
            "--deny-warnings" => {
                deny_warnings = true;
                i += 1;
            }
            a if !a.starts_with('-') => {
                target = Some(PathBuf::from(a));
                i += 1;
            }
            other => return Err((2, format!("unknown lint option {other}"))),
        }
    }
    let path = target.unwrap_or_else(|| PathBuf::from("."));
    let mut files = Vec::new();
    collect_mn_files(&path, &mut files).map_err(|e| (1, e))?;
    let mut findings = Vec::new();
    for f in &files {
        lint_file(f, &mut findings);
    }
    if json {
        let items: Vec<String> = findings
            .iter()
            .map(|f| {
                format!(
                    "{{\"file\":\"{}\",\"line\":{},\"code\":\"{}\",\"severity\":\"{}\",\"message\":\"{}\"}}",
                    json_esc(&f.file),
                    f.line,
                    f.code,
                    f.severity,
                    json_esc(&f.message)
                )
            })
            .collect();
        let _ = writeln!(std::io::stdout(), "[{}]", items.join(","));
    } else if findings.is_empty() {
        let _ = writeln!(
            std::io::stdout(),
            "OK: 0 lint findings across {} file(s)",
            files.len()
        );
    } else {
        for f in &findings {
            let _ = writeln!(
                std::io::stdout(),
                "{}:{}: {} [{}] {}",
                f.file,
                f.line,
                f.severity,
                f.code,
                f.message
            );
        }
    }
    if deny_warnings && findings.iter().any(|f| f.severity == "warning") {
        return Err((1, format!("lint failed with {} warning(s)", findings.len())));
    }
    Ok(())
}
