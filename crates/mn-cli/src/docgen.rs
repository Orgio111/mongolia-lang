//! `mn doc` — Bilingual Markdown/HTML documentation generator from `///` doc comments.

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

struct DocItem {
    kind: String,
    signature: String,
    doc: String,
    file: String,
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

fn extract_docs(path: &Path, items: &mut Vec<DocItem>) {
    let Ok(src) = fs::read_to_string(path) else {
        return;
    };
    let file = path.to_string_lossy().into_owned();
    let mut pending: Vec<String> = Vec::new();
    for line in src.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("///") {
            pending.push(rest.trim().to_string());
            continue;
        }
        let decl = [
            ("pub fn ", "fn"),
            ("fn ", "fn"),
            ("функц ", "функц"),
            ("pub функц ", "функц"),
            ("struct ", "struct"),
            ("бүтэц ", "бүтэц"),
            ("enum ", "enum"),
            ("тоочил ", "тоочил"),
            ("trait ", "trait"),
            ("шинж ", "шинж"),
        ]
        .iter()
        .find(|(prefix, _)| trimmed.starts_with(prefix));
        if let Some((_, kind)) = decl {
            let sig = trimmed
                .split('{')
                .next()
                .unwrap_or(trimmed)
                .trim()
                .to_string();
            items.push(DocItem {
                kind: (*kind).into(),
                signature: sig,
                doc: pending.join("\n"),
                file: file.clone(),
            });
            pending.clear();
        } else if !trimmed.is_empty() && !trimmed.starts_with('@') {
            pending.clear();
        }
    }
}

fn html_esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

pub fn run(args: &[String]) -> Result<(), (u8, String)> {
    let mut target = None;
    let mut html = false;
    let mut out_dir: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                let _ = writeln!(
                    std::io::stdout(),
                    "mn doc FILE_OR_DIR [--format=md|html] [-o OUT_DIR]"
                );
                return Ok(());
            }
            "--format=html" => {
                html = true;
                i += 1;
            }
            "--format=md" => {
                html = false;
                i += 1;
            }
            "--format" if i + 1 < args.len() => {
                html = args[i + 1] == "html";
                i += 2;
            }
            "-o" | "--out" if i + 1 < args.len() => {
                out_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            a if !a.starts_with('-') => {
                target = Some(PathBuf::from(a));
                i += 1;
            }
            other => return Err((2, format!("unknown doc option {other}"))),
        }
    }
    let path = target.unwrap_or_else(|| PathBuf::from("."));
    let mut files = Vec::new();
    collect_mn_files(&path, &mut files).map_err(|e| (1, e))?;
    let mut items = Vec::new();
    for f in &files {
        extract_docs(f, &mut items);
    }
    let rendered = if html {
        let mut s = String::from(
            "<!DOCTYPE html><html lang=\"mn\"><head><meta charset=\"utf-8\"><title>Mongolia Docs</title><style>body{font-family:sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem}pre{background:#f4f4f6;padding:.6rem;border-radius:6px}</style></head><body><h1>Mongolia API Documentation</h1>\n",
        );
        for it in &items {
            s.push_str(&format!(
                "<section><h3>[{}] <code>{}</code></h3><p><small>{}</small></p><p>{}</p></section>\n",
                html_esc(&it.kind),
                html_esc(&it.signature),
                html_esc(&it.file),
                html_esc(&it.doc)
            ));
        }
        s.push_str("</body></html>\n");
        s
    } else {
        let mut s = String::from("# Mongolia API Documentation\n\n");
        for it in &items {
            s.push_str(&format!(
                "## `{}`\n\n- **Kind:** `{}`\n- **File:** `{}`\n",
                it.signature, it.kind, it.file
            ));
            if !it.doc.is_empty() {
                s.push_str(&format!("\n{}\n", it.doc));
            }
            s.push('\n');
        }
        s
    };
    if let Some(dir) = out_dir {
        fs::create_dir_all(&dir).map_err(|e| (1, e.to_string()))?;
        let fname = if html { "index.html" } else { "API.md" };
        let dest = dir.join(fname);
        fs::write(&dest, &rendered).map_err(|e| (1, e.to_string()))?;
        let _ = writeln!(
            std::io::stdout(),
            "Generated {} ({} item(s))",
            dest.display(),
            items.len()
        );
    } else {
        let _ = std::io::stdout().write_all(rendered.as_bytes());
    }
    Ok(())
}
