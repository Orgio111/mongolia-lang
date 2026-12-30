use lsp_server::{Connection, Message, Notification, Response};
use mn_core::{
    diagnostics, engine,
    frontend::{self, TokenKind},
};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    io::{self, BufRead},
    thread::{self, JoinHandle},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const MAX_FRAME_BYTES: usize = 8 * 1024 * 1024;
const MAX_HEADER_BYTES: usize = 8 * 1024;
const MAX_HEADER_LINE_BYTES: usize = 4 * 1024;

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn read_header_line(input: &mut impl BufRead) -> io::Result<Option<Vec<u8>>> {
    let mut line = Vec::new();
    loop {
        let chunk = input.fill_buf()?;
        if chunk.is_empty() {
            if line.is_empty() {
                return Ok(None);
            }
            return Err(invalid_data("unexpected EOF in LSP header"));
        }
        let newline = chunk.iter().position(|byte| *byte == b'\n');
        let amount = newline.map_or(chunk.len(), |index| index + 1);
        let length = line
            .len()
            .checked_add(amount)
            .filter(|length| *length <= MAX_HEADER_LINE_BYTES)
            .ok_or_else(|| invalid_data("LSP header exceeds size limit"))?;
        line.extend_from_slice(&chunk[..amount]);
        input.consume(amount);
        if newline.is_some() {
            return Ok(Some(line));
        }
        debug_assert_eq!(line.len(), length);
    }
}

fn read_message(input: &mut impl BufRead) -> io::Result<Option<Message>> {
    let mut content_length = None;
    let mut header_bytes: usize = 0;
    loop {
        let Some(line) = read_header_line(input)? else {
            return if header_bytes == 0 {
                Ok(None)
            } else {
                Err(invalid_data("unexpected EOF in LSP header"))
            };
        };
        header_bytes = header_bytes
            .checked_add(line.len())
            .filter(|length| *length <= MAX_HEADER_BYTES)
            .ok_or_else(|| invalid_data("LSP headers exceed size limit"))?;
        if line == b"\r\n" {
            break;
        }
        let header = line
            .strip_suffix(b"\r\n")
            .ok_or_else(|| invalid_data("malformed LSP header"))?;
        let colon = header
            .iter()
            .position(|byte| *byte == b':')
            .ok_or_else(|| invalid_data("malformed LSP header"))?;
        let name = &header[..colon];
        let value = std::str::from_utf8(&header[colon + 1..])
            .map_err(|error| invalid_data(format!("invalid LSP header: {error}")))?
            .trim();
        if name.eq_ignore_ascii_case(b"Content-Length") {
            if content_length.is_some() {
                return Err(invalid_data("duplicate Content-Length header"));
            }
            let size = value
                .parse::<usize>()
                .map_err(|error| invalid_data(format!("invalid Content-Length: {error}")))?;
            if size > MAX_FRAME_BYTES {
                return Err(invalid_data("LSP frame exceeds size limit"));
            }
            content_length = Some(size);
        }
    }
    let size = content_length.ok_or_else(|| invalid_data("missing Content-Length header"))?;
    let mut body = vec![0; size];
    input.read_exact(&mut body)?;
    serde_json::from_slice(&body)
        .map(Some)
        .map_err(|error| invalid_data(format!("malformed LSP payload: {error}")))
}

struct StdioThreads {
    reader: JoinHandle<io::Result<()>>,
    writer: JoinHandle<io::Result<()>>,
}

impl StdioThreads {
    fn join(self) -> io::Result<()> {
        self.reader
            .join()
            .map_err(|_| io::Error::other("LSP reader thread panicked"))??;
        self.writer
            .join()
            .map_err(|_| io::Error::other("LSP writer thread panicked"))??;
        Ok(())
    }
}

fn stdio_connection() -> io::Result<(Connection, StdioThreads)> {
    let (reader_sender, reader_receiver) = crossbeam_channel::bounded(1);
    let (writer_sender, writer_receiver) = crossbeam_channel::bounded(1);
    let connection = Connection {
        sender: writer_sender,
        receiver: reader_receiver,
    };
    let reader = thread::Builder::new()
        .name("MnLspReader".into())
        .spawn(move || {
            let stdin = io::stdin();
            let mut stdin = stdin.lock();
            while let Some(message) = read_message(&mut stdin)? {
                let is_exit = matches!(&message, Message::Notification(notification) if notification.method == "exit");
                if reader_sender.send(message).is_err() || is_exit {
                    break;
                }
            }
            Ok(())
        })?;
    let writer = thread::Builder::new()
        .name("MnLspWriter".into())
        .spawn(move || {
            let stdout = io::stdout();
            let mut stdout = stdout.lock();
            for message in writer_receiver {
                message.write(&mut stdout)?;
            }
            Ok(())
        })?;
    Ok((connection, StdioThreads { reader, writer }))
}
fn units(s: &str, utf8: bool) -> usize {
    if utf8 {
        s.len()
    } else {
        s.encode_utf16().count()
    }
}
fn pos(s: &str, i: usize, utf8: bool) -> Value {
    let prefix = &s[..i];
    let last = prefix.rsplit('\n').next().unwrap_or("");
    json!({"line":prefix.bytes().filter(|&b|b==b'\n').count(),"character":units(last.trim_end_matches('\r'),utf8)})
}
fn offset(s: &str, p: &Value, utf8: bool) -> Option<usize> {
    let line = usize::try_from(p["line"].as_u64()?).ok()?;
    let start = if line == 0 {
        0
    } else {
        s.match_indices('\n').nth(line - 1)?.0 + 1
    };
    let raw = s[start..].split('\n').next()?;
    let body = raw.strip_suffix('\r').unwrap_or(raw);
    let mut col = 0;
    let target = usize::try_from(p["character"].as_u64()?).ok()?;
    for (i, c) in body.char_indices() {
        if col == target {
            return Some(start + i);
        }
        col += if utf8 { c.len_utf8() } else { c.len_utf16() };
    }
    (target >= col).then_some(start + body.len())
}
fn range(s: &str, a: usize, b: usize, u: bool) -> Value {
    json!({"start":pos(s,a,u),"end":pos(s,b,u)})
}
fn diagnostics_for(s: &str, u: bool, lang: &str) -> Vec<Value> {
    frontend::parse(s).and_then(|p|engine::check(&p)).err().map(|e|json!({"severity":1,"source":"mn","code":e.code,"message":diagnostics::render_detail(&e,lang),"range":range(s,e.span.start,e.span.end,u)})).into_iter().collect()
}
fn edit(s: &mut String, v: &Value, u: bool) -> Option<()> {
    for change in v.as_array()? {
        let t = change["text"].as_str()?;
        let (a, b) = if change["range"].is_null() {
            (0, s.len())
        } else {
            (
                offset(s, &change["range"]["start"], u)?,
                offset(s, &change["range"]["end"], u)?,
            )
        };
        if a > b || s.len() - (b - a) + t.len() > frontend::MAX_SOURCE_BYTES {
            return None;
        }
        s.replace_range(a..b, t);
    }
    Some(())
}
#[allow(clippy::type_complexity)]
fn fn_defs(s: &str) -> Vec<(String, usize, usize, Vec<(String, String)>, String)> {
    let Ok(tokens) = frontend::lex(s) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < tokens.len() {
        if matches!(&tokens[i].kind, frontend::TokenKind::Word(k) if k == "fn")
            && matches!(&tokens[i + 1].kind, frontend::TokenKind::Word(_))
        {
            let name_tok = &tokens[i + 1];
            let name = s[name_tok.span.start..name_tok.span.end].to_string();
            let (params, result) = signature_of(s, &tokens, i + 2);
            out.push((name, name_tok.span.start, name_tok.span.end, params, result));
            i += 2;
        } else {
            i += 1;
        }
    }
    out
}

fn collect_type_text(
    s: &str,
    tokens: &[frontend::Token],
    i: &mut usize,
    stop_at_brace: bool,
) -> String {
    let mut ttext = String::new();
    let mut depth = 0usize;
    while *i < tokens.len() {
        match &tokens[*i].kind {
            frontend::TokenKind::Symbol('{') if stop_at_brace => break,
            frontend::TokenKind::Symbol(',') | frontend::TokenKind::Symbol(')')
                if !stop_at_brace && depth == 0 =>
            {
                break;
            }
            frontend::TokenKind::Symbol('=') | frontend::TokenKind::Symbol(';')
                if stop_at_brace && depth == 0 =>
            {
                break;
            }
            frontend::TokenKind::Word(k)
                if stop_at_brace && matches!(k.as_str(), "requires" | "ensures") =>
            {
                break;
            }
            frontend::TokenKind::Symbol('<') => {
                depth += 1;
                ttext.push_str(&s[tokens[*i].span.start..tokens[*i].span.end]);
                *i += 1;
            }
            frontend::TokenKind::Symbol('>') => {
                depth = depth.saturating_sub(1);
                ttext.push_str(&s[tokens[*i].span.start..tokens[*i].span.end]);
                *i += 1;
            }
            frontend::TokenKind::Symbol('[')
            | frontend::TokenKind::Symbol(']')
            | frontend::TokenKind::Symbol(',') => {
                ttext.push_str(&s[tokens[*i].span.start..tokens[*i].span.end]);
                *i += 1;
            }
            frontend::TokenKind::Word(_) | frontend::TokenKind::Number(_) => {
                ttext.push_str(&s[tokens[*i].span.start..tokens[*i].span.end]);
                *i += 1;
            }
            _ => {
                if stop_at_brace {
                    break;
                }
                *i += 1;
            }
        }
    }
    ttext
}

fn signature_of(
    s: &str,
    tokens: &[frontend::Token],
    mut i: usize,
) -> (Vec<(String, String)>, String) {
    let mut params = Vec::new();
    if i >= tokens.len() || tokens[i].kind != frontend::TokenKind::Symbol('(') {
        return (params, "()".into());
    }
    i += 1;
    while i < tokens.len() && tokens[i].kind != frontend::TokenKind::Symbol(')') {
        if let frontend::TokenKind::Word(pn) = &tokens[i].kind {
            let pname = pn.clone();
            i += 1;
            let ty = if i < tokens.len() && tokens[i].kind == frontend::TokenKind::Symbol(':') {
                i += 1;
                let t = collect_type_text(s, tokens, &mut i, false);
                if t.is_empty() {
                    "unknown".into()
                } else {
                    t
                }
            } else {
                "unknown".into()
            };
            params.push((pname, ty));
        } else {
            i += 1;
        }
        if i < tokens.len() && tokens[i].kind == frontend::TokenKind::Symbol(',') {
            i += 1;
        }
    }
    if i < tokens.len() && tokens[i].kind == frontend::TokenKind::Symbol(')') {
        i += 1;
    }
    let result = if i < tokens.len() && tokens[i].kind == frontend::TokenKind::Arrow {
        i += 1;
        let t = collect_type_text(s, tokens, &mut i, true);
        if t.is_empty() {
            "()".into()
        } else {
            t
        }
    } else {
        "()".into()
    };
    (params, result)
}

fn let_types(s: &str, tokens: &[frontend::Token]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 3 < tokens.len() {
        if matches!(&tokens[i].kind, TokenKind::Word(k) if k == "let") {
            let mut j = i + 1;
            if matches!(tokens.get(j).map(|t| &t.kind), Some(TokenKind::Word(k)) if k == "mut") {
                j += 1;
            }
            if let Some(name_tok) = tokens.get(j) {
                if matches!(name_tok.kind, TokenKind::Word(_))
                    && matches!(
                        tokens.get(j + 1).map(|t| &t.kind),
                        Some(TokenKind::Symbol(':'))
                    )
                {
                    let name = s[name_tok.span.start..name_tok.span.end].to_string();
                    let mut k = j + 2;
                    let ty = collect_type_text(s, tokens, &mut k, true);
                    if !ty.is_empty() {
                        out.push((name, ty));
                    }
                    i = k;
                    continue;
                }
            }
        }
        i += 1;
    }
    out
}

const BILINGUAL_COMPLETIONS: &[(&str, u32)] = &[
    ("fn", 14),
    ("функц", 14),
    ("let", 14),
    ("хувьсагч", 14),
    ("mut", 14),
    ("өөрчлөгдөх", 14),
    ("const", 14),
    ("if", 14),
    ("хэрэв", 14),
    ("else", 14),
    ("үгүйбол", 14),
    ("while", 14),
    ("зуур", 14),
    ("for", 14),
    ("бүр", 14),
    ("in", 14),
    ("дотор", 14),
    ("return", 14),
    ("буцаах", 14),
    ("struct", 14),
    ("бүтэц", 14),
    ("enum", 14),
    ("match", 14),
    ("тохируулах", 14),
    ("match_bits", 14),
    ("бит_тааруулах", 14),
    ("import", 14),
    ("импорт", 14),
    ("print", 3),
    ("хэвлэх", 3),
    ("spawn", 14),
    ("ажил", 14),
    ("comptime", 14),
    ("компиляцийн", 14),
    ("requires", 14),
    ("шаардана", 14),
    ("ensures", 14),
    ("батална", 14),
    ("Tensor", 7),
    ("Array", 7),
    ("BitSlice", 7),
    ("БитЗүсмэл", 7),
    ("Channel", 7),
    ("Суваг", 7),
    ("Allocator", 7),
    ("Хуваарилагч", 7),
    ("kernel", 14),
    ("цөм", 14),
];

fn index_workspace_dir(root: &std::path::Path, out: &mut HashMap<String, String>) {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        if out.len() >= 256 {
            break;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if out.len() >= 256 {
                break;
            }
            let path = entry.path();
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if !matches!(name, "target" | ".git" | "node_modules" | ".mn-cache") {
                    stack.push(path);
                }
            } else if path.extension().and_then(|e| e.to_str()) == Some("mn")
                && meta.len() <= frontend::MAX_SOURCE_BYTES as u64
            {
                if let Ok(text) = std::fs::read_to_string(&path) {
                    let uri = format!("file://{}", path.to_string_lossy());
                    out.entry(uri).or_insert(text);
                }
            }
        }
    }
}

fn uri_to_path(uri: &str) -> Option<std::path::PathBuf> {
    let raw = uri.strip_prefix("file://")?;
    Some(std::path::PathBuf::from(raw))
}

fn query_with_workspace(
    method: &str,
    uri: &str,
    s: &str,
    workspace: &HashMap<String, String>,
    p: &Value,
    u: bool,
) -> Option<Value> {
    let tokens = frontend::lex(s).ok()?;
    if method == "textDocument/formatting" {
        let mut edits = vec![];
        for pair in tokens.windows(2) {
            let a = pair[0].span.end;
            let b = pair[1].span.start;
            let gap = s.get(a..b)?;
            if gap.len() > 1 && gap.bytes().all(|v| v == b' ') && pair[1].kind != TokenKind::Eof {
                edits.push(json!({"range":range(s,a,b,u),"newText":" "}))
            }
        }
        return Some(json!(edits));
    }
    let defs: Vec<_> = tokens
        .windows(2)
        .filter(|w| matches!(&w[0].kind,TokenKind::Word(k) if k=="fn"))
        .map(|w| &w[1])
        .collect();
    if method == "textDocument/completion" {
        let mut seen = std::collections::HashSet::new();
        let mut items = Vec::new();
        for t in &defs {
            let label = &s[t.span.start..t.span.end];
            if seen.insert(label.to_string()) {
                items.push(json!({"label": label, "kind": 3}));
            }
        }
        for (other_uri, other_src) in workspace {
            if other_uri == uri {
                continue;
            }
            for (name, _, _, _, _) in fn_defs(other_src) {
                if seen.insert(name.clone()) {
                    items.push(json!({"label": name, "kind": 3}));
                }
            }
        }
        for &(kw, kind) in BILINGUAL_COMPLETIONS {
            if seen.insert(kw.to_string()) {
                items.push(json!({"label": kw, "kind": kind}));
            }
        }
        return Some(json!(items));
    }
    if method == "textDocument/hover" {
        let i = offset(s, &p["position"], u)?;
        let tok = tokens
            .iter()
            .find(|t| t.span.start <= i && i < t.span.end)?;
        let sym = &s[tok.span.start..tok.span.end];
        let defs2 = fn_defs(s);
        if let Some((name, _, _, params, result)) = defs2
            .iter()
            .find(|(n, a, b, _, _)| (*a <= i && i < *b) || n == sym)
        {
            let sig = format!(
                "fn {}({}) -> {}",
                name,
                params
                    .iter()
                    .map(|(pn, pt)| format!("{pn}: {pt}"))
                    .collect::<Vec<_>>()
                    .join(", "),
                result
            );
            return Some(
                json!({"contents":{"kind":"markdown","value":sig},"range":range(s,tok.span.start,tok.span.end,u)}),
            );
        }
        if let Some((name, ty)) = let_types(s, &tokens).into_iter().find(|(n, _)| n == sym) {
            return Some(json!({
                "contents": {"kind": "markdown", "value": format!("let {name}: {ty}")},
                "range": range(s, tok.span.start, tok.span.end, u)
            }));
        }
        for (other_uri, other_src) in workspace {
            if other_uri == uri {
                continue;
            }
            if let Some((name, _, _, params, result)) = fn_defs(other_src)
                .into_iter()
                .find(|(n, _, _, _, _)| n == sym)
            {
                let sig = format!(
                    "fn {}({}) -> {}",
                    name,
                    params
                        .iter()
                        .map(|(pn, pt)| format!("{pn}: {pt}"))
                        .collect::<Vec<_>>()
                        .join(", "),
                    result
                );
                return Some(
                    json!({"contents":{"kind":"markdown","value":sig},"range":range(s,tok.span.start,tok.span.end,u)}),
                );
            }
        }
        return None;
    }
    if method == "textDocument/references" {
        let i = offset(s, &p["position"], u)?;
        let tok = tokens
            .iter()
            .find(|t| t.span.start <= i && i < t.span.end)?;
        let name = &s[tok.span.start..tok.span.end];
        let mut locs = Vec::new();
        for t in &tokens {
            if let TokenKind::Word(w) = &t.kind {
                if w == name {
                    locs.push(json!({"uri":p["textDocument"]["uri"],"range":range(s,t.span.start,t.span.end,u)}));
                }
            }
        }
        return Some(json!(locs));
    }
    if method == "textDocument/rename" {
        let i = offset(s, &p["position"], u)?;
        let new_name = p["newName"].as_str()?;
        if new_name.is_empty() || !new_name.chars().all(|c| c == '_' || c.is_alphanumeric()) {
            return None;
        }
        let tok = tokens
            .iter()
            .find(|t| t.span.start <= i && i < t.span.end)?;
        let name = s[tok.span.start..tok.span.end].to_string();
        let mut edits = Vec::new();
        for t in &tokens {
            if let TokenKind::Word(w) = &t.kind {
                if *w == name {
                    edits.push(
                        json!({"range":range(s,t.span.start,t.span.end,u),"newText":new_name}),
                    );
                }
            }
        }
        if edits.is_empty() {
            return None;
        }
        return Some(json!({"changes":{p["textDocument"]["uri"].as_str()?: edits}}));
    }
    if method == "textDocument/signatureHelp" {
        let i = offset(s, &p["position"], u)?;
        let mut call_name: Option<String> = None;
        for w in tokens.windows(2) {
            if w[1].kind == TokenKind::Symbol('(') && w[1].span.start < i {
                if let TokenKind::Word(n) = &w[0].kind {
                    call_name = Some(n.clone());
                }
            }
        }
        let active = {
            let mut depth = 0i32;
            let mut commas = 0usize;
            let mut in_call = false;
            for t in &tokens {
                if t.span.start >= i {
                    break;
                }
                match t.kind {
                    TokenKind::Symbol('(') => {
                        depth += 1;
                        in_call = true;
                        commas = 0;
                    }
                    TokenKind::Symbol(')') => {
                        depth -= 1;
                        if depth == 0 {
                            in_call = false;
                        }
                    }
                    TokenKind::Symbol(',') if in_call && depth == 1 => commas += 1,
                    _ => {}
                }
            }
            commas
        };
        let name = call_name?;
        let defs2 = fn_defs(s);
        let (_, _, _, params, result) = defs2.iter().find(|(n, _, _, _, _)| *n == name)?;
        let label = format!(
            "{}({}) -> {}",
            name,
            params
                .iter()
                .map(|(pn, pt)| format!("{pn}: {pt}"))
                .collect::<Vec<_>>()
                .join(", "),
            result
        );
        return Some(
            json!({"signatures":[{"label":label,"parameters":params.iter().map(|(pn, pt)| json!({"label":format!("{pn}: {pt}")})).collect::<Vec<_>>()}],"activeSignature":0,"activeParameter":active}),
        );
    }
    if method == "textDocument/semanticTokens/full" {
        let mut data: Vec<u32> = Vec::new();
        let mut prev_line = 0u32;
        let mut prev_char = 0u32;
        let legend_kw: Vec<&str> = vec![
            "fn", "let", "mut", "const", "if", "else", "loop", "while", "for", "in", "return",
            "break", "continue", "move", "struct", "enum", "trait", "impl", "import", "pub",
            "print", "grad",
        ];
        for t in &tokens {
            let ty: u32 = match &t.kind {
                TokenKind::Word(w) if legend_kw.contains(&w.as_str()) => 0,
                TokenKind::Str(_) => 1,
                TokenKind::Number(_) => 2,
                TokenKind::Word(_) => 3,
                _ => continue,
            };
            let posv = pos(s, t.span.start, u);
            let line = posv["line"].as_u64().unwrap_or(0) as u32;
            let ch = posv["character"].as_u64().unwrap_or(0) as u32;
            let (dl, dc) = if line == prev_line {
                (0, ch - prev_char)
            } else {
                (line - prev_line, ch)
            };
            let len = units(&s[t.span.start..t.span.end], u) as u32;
            data.extend_from_slice(&[dl, dc, len, ty, 0]);
            prev_line = line;
            prev_char = ch;
        }
        return Some(json!({"data":data}));
    }
    if method == "textDocument/prepareRename" {
        let i = offset(s, &p["position"], u)?;
        let tok = tokens
            .iter()
            .find(|t| t.span.start <= i && i < t.span.end)?;
        return Some(range(s, tok.span.start, tok.span.end, u));
    }
    // textDocument/definition: local first (exact phase22_protocol compatibility), then cross-file workspace index.
    let i = offset(s, &p["position"], u)?;
    let token = tokens.windows(2).find(|w| {
        w[0].span.start <= i && i < w[0].span.end && w[1].kind == TokenKind::Symbol('(')
    })?;
    if let Some(d) = defs.iter().find(|d| d.kind == token[0].kind) {
        return Some(
            json!({"uri":p["textDocument"]["uri"],"range":range(s,d.span.start,d.span.end,u)}),
        );
    }
    let target_name = &s[token[0].span.start..token[0].span.end];
    for (other_uri, other_src) in workspace {
        if other_uri == uri {
            continue;
        }
        if let Some((_, a, b, _, _)) = fn_defs(other_src)
            .into_iter()
            .find(|(n, _, _, _, _)| n == target_name)
        {
            return Some(json!({"uri": other_uri, "range": range(other_src, a, b, u)}));
        }
    }
    None
}

#[cfg(test)]
fn query(method: &str, s: &str, p: &Value, u: bool) -> Option<Value> {
    query_with_workspace(method, "file:///local.mn", s, &HashMap::new(), p, u)
}

pub fn run_stdio() -> Result<()> {
    let (c, threads) = stdio_connection()?;
    let (id, params) = c.initialize_start()?;
    let u = params
        .pointer("/capabilities/general/positionEncodings")
        .and_then(Value::as_array)
        .is_some_and(|a| a.iter().any(|v| v == "utf-8"));
    let lang = if params["locale"].as_str().unwrap_or("").starts_with("mn") {
        "mn"
    } else {
        "en"
    };
    let mut workspace_docs: HashMap<String, String> = HashMap::new();
    if let Some(root_uri) = params["rootUri"].as_str() {
        if let Some(path) = uri_to_path(root_uri) {
            index_workspace_dir(&path, &mut workspace_docs);
        }
    }
    if let Some(folders) = params["workspaceFolders"].as_array() {
        for f in folders {
            if let Some(furi) = f["uri"].as_str() {
                if let Some(path) = uri_to_path(furi) {
                    index_workspace_dir(&path, &mut workspace_docs);
                }
            }
        }
    }
    c.initialize_finish(id,json!({"capabilities":{"positionEncoding":if u{"utf-8"}else{"utf-16"},"textDocumentSync":2,"definitionProvider":true,"completionProvider":{},"documentFormattingProvider":true,"hoverProvider":true,"referencesProvider":true,"renameProvider":{"prepareProvider":true},"signatureHelpProvider":{"triggerCharacters":[",","("]},"semanticTokensProvider":{"legend":{"tokenTypes":["keyword","string","number","variable"],"tokenModifiers":[]},"full":true},"documentFormattingOptions":{},"codeActionProvider":true}}))?;
    let mut docs: HashMap<String, (i64, String)> = HashMap::new();
    for msg in &c.receiver {
        match msg {
            Message::Request(r) => {
                if c.handle_shutdown(&r)? {
                    break;
                }
                let reply = match r.method.as_str() {
                    "textDocument/definition"
                    | "textDocument/completion"
                    | "textDocument/formatting"
                    | "textDocument/hover"
                    | "textDocument/references"
                    | "textDocument/rename"
                    | "textDocument/prepareRename"
                    | "textDocument/signatureHelp"
                    | "textDocument/semanticTokens/full" => Response::new_ok(
                        r.id,
                        r.params["textDocument"]["uri"].as_str().and_then(|uri| {
                            docs.get(uri).and_then(|(_, s)| {
                                query_with_workspace(
                                    &r.method,
                                    uri,
                                    s,
                                    &workspace_docs,
                                    &r.params,
                                    u,
                                )
                            })
                        }),
                    ),
                    _ => Response::new_err(r.id, -32601, "Unsupported method".into()),
                };
                c.sender.send(reply.into())?;
            }
            Message::Notification(n) => {
                let p = &n.params;
                let doc = &p["textDocument"];
                let Some(uri) = doc["uri"].as_str() else {
                    continue;
                };
                let version = doc["version"].as_i64();
                let list = match n.method.as_str() {
                    "textDocument/didClose" => {
                        docs.remove(uri);
                        vec![]
                    }
                    "textDocument/didOpen" | "textDocument/didChange" => {
                        let Some(v) = version else { continue };
                        let s = if n.method.ends_with("didOpen") {
                            let Some(s) = doc["text"]
                                .as_str()
                                .filter(|s| s.len() <= frontend::MAX_SOURCE_BYTES)
                            else {
                                continue;
                            };
                            s.to_owned()
                        } else {
                            let Some((old, prior)) = docs.get(uri) else {
                                continue;
                            };
                            if v <= *old {
                                continue;
                            }
                            let mut s = prior.clone();
                            if edit(&mut s, &p["contentChanges"], u).is_none() {
                                continue;
                            }
                            s
                        };
                        let list = diagnostics_for(&s, u, lang);
                        workspace_docs.insert(uri.to_owned(), s.clone());
                        docs.insert(uri.to_owned(), (v, s));
                        list
                    }
                    _ => continue,
                };
                c.sender.send(
                    Notification::new(
                        "textDocument/publishDiagnostics".into(),
                        json!({"uri":uri,"diagnostics":list,"version":version}),
                    )
                    .into(),
                )?;
            }
            _ => {}
        }
    }
    drop(c);
    threads.join()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unicode_positions() {
        let src = "ф😀\r\nө";
        for utf8 in [true, false] {
            for byte in [0, 2, 6, 8, 10] {
                assert_eq!(offset(src, &pos(src, byte, utf8), utf8), Some(byte));
            }
            assert_eq!(
                offset(src, &json!({"line":0,"character":if utf8{3}else{2}}), utf8),
                None
            );
        }
    }
    #[test]
    fn rejects_oversized_frame_before_allocation() {
        let mut input = std::io::Cursor::new(
            format!("Content-Length: {}\r\n\r\n", MAX_FRAME_BYTES + 1).into_bytes(),
        );
        let error = read_message(&mut input).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("LSP frame exceeds size limit"));
    }

    #[test]
    fn reads_valid_frame() {
        let body = br#"{"jsonrpc":"2.0","method":"exit"}"#;
        let mut input = std::io::Cursor::new(
            format!("Content-Length: {}\r\n\r\n", body.len())
                .into_bytes()
                .into_iter()
                .chain(body.iter().copied())
                .collect::<Vec<_>>(),
        );
        assert!(matches!(
            read_message(&mut input).unwrap(),
            Some(Message::Notification(notification)) if notification.method == "exit"
        ));
    }

    #[test]
    fn formatting_preserves_comments_and_strings() {
        let src = "функц   main() { /* keep   me */ хэвлэх(\"a   b\"); }";
        let method = "textDocument/formatting";
        let edits = query(method, src, &Value::Null, false).unwrap();
        assert_eq!(edits.as_array().unwrap().len(), 1);
        let change = json!([{"range":edits[0]["range"],"text":edits[0]["newText"]}]);
        let mut result = src.to_string();
        edit(&mut result, &change, false).unwrap();
        assert_eq!(result, src.replacen("функц   ", "функц ", 1));
        assert_eq!(query(method, &result, &Value::Null, false), Some(json!([])));
    }

    #[test]
    fn multifile_definition_tensor_shape_hover_and_bilingual_completion() {
        let lib_uri = "file:///ws/mathlib.mn";
        let lib_src = "pub fn matmul23(a: Tensor<f64,[2,3]>, b: Tensor<f64,[3,4]>) -> Tensor<f64,[2,4]> { return a @ b; }";
        let main_uri = "file:///ws/main.mn";
        let main_src = "import mathlib;\nfn main() { let x: Tensor<f64,[2,3]> = [[1.0,2.0,3.0],[4.0,5.0,6.0]]; print(mathlib::matmul23(x, x)); }";
        let mut ws = HashMap::new();
        ws.insert(lib_uri.to_string(), lib_src.to_string());
        ws.insert(main_uri.to_string(), main_src.to_string());

        let call_col = main_src.lines().nth(1).unwrap().find("matmul23").unwrap();
        let def_params = json!({"textDocument": {"uri": main_uri}, "position": {"line": 1, "character": call_col + 1}});
        let def = query_with_workspace(
            "textDocument/definition",
            main_uri,
            main_src,
            &ws,
            &def_params,
            true,
        )
        .unwrap();
        assert_eq!(def["uri"], lib_uri);

        let hov = query_with_workspace(
            "textDocument/hover",
            main_uri,
            main_src,
            &ws,
            &def_params,
            true,
        )
        .unwrap();
        let hov_text = hov["contents"]["value"].as_str().unwrap();
        assert!(
            hov_text.contains("Tensor<f64,[2,3]>") && hov_text.contains("Tensor<f64,[2,4]>"),
            "{hov_text}"
        );

        let let_col = main_src.lines().nth(1).unwrap().find("x:").unwrap();
        let let_hov = query_with_workspace(
            "textDocument/hover",
            main_uri,
            main_src,
            &ws,
            &json!({"textDocument": {"uri": main_uri}, "position": {"line": 1, "character": let_col}}),
            true,
        ).unwrap();
        assert!(let_hov["contents"]["value"]
            .as_str()
            .unwrap()
            .contains("Tensor<f64,[2,3]>"));

        let comp = query_with_workspace(
            "textDocument/completion",
            main_uri,
            main_src,
            &ws,
            &json!({"textDocument": {"uri": main_uri}, "position": {"line": 1, "character": 0}}),
            true,
        )
        .unwrap();
        let labels: Vec<&str> = comp
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v["label"].as_str())
            .collect();
        assert!(labels.contains(&"matmul23"));
        assert!(
            labels.contains(&"функц")
                && labels.contains(&"хувьсагч")
                && labels.contains(&"BitSlice")
        );
    }
}
