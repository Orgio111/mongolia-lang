#![forbid(unsafe_code)]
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
fn type_label(t: &frontend::Type) -> String {
    match t {
        frontend::Type::I8 => "i8".into(),
        frontend::Type::I16 => "i16".into(),
        frontend::Type::I32 => "i32".into(),
        frontend::Type::I64 => "i64".into(),
        frontend::Type::U8 => "u8".into(),
        frontend::Type::U16 => "u16".into(),
        frontend::Type::U32 => "u32".into(),
        frontend::Type::U64 => "u64".into(),
        frontend::Type::F16 => "f16".into(),
        frontend::Type::F32 => "f32".into(),
        frontend::Type::F64 => "f64".into(),
        frontend::Type::BF16 => "bf16".into(),
        frontend::Type::Bool => "bool".into(),
        frontend::Type::String => "string".into(),
        frontend::Type::Unit => "()".into(),
        frontend::Type::Named(n, s) => format!("{n}<{:?}>", s.ty()),
        frontend::Type::Data(d) => format!("data#{}", d.declaration),
        frontend::Type::Array(n) => format!("Array<{n}>"),
        frontend::Type::VectorI64 => "Vec<i64>".into(),
        frontend::Type::MapI64 => "Map<i64,i64>".into(),
        frontend::Type::SetI64 => "Set<i64>".into(),
        frontend::Type::OptionI64 => "Option<i64>".into(),
        frontend::Type::ResultI64 => "Result<i64>".into(),
        frontend::Type::Tensor(r, c) => format!("Tensor<f64,[{r},{c}]>"),
        frontend::Type::TensorBF16(r, c) => format!("Tensor<bf16,[{r},{c}]>"),
        frontend::Type::TensorFP16(r, c) => format!("Tensor<f16,[{r},{c}]>"),
        frontend::Type::TensorDyn => "Tensor<f64,[]>".into(),
        frontend::Type::VectorU8 => "Vec<u8>".into(),
        frontend::Type::MapStrI64 => "Map<string,i64>".into(),
        frontend::Type::Allocator => "Allocator".into(),
        frontend::Type::F8E4M3 => "f8_e4m3".into(),
        frontend::Type::I4 => "i4".into(),
        frontend::Type::Trit => "trit".into(),
        frontend::Type::Simd(n) => format!("SIMD<f64,{n}>"),
        frontend::Type::ChannelI64 => "Channel<i64>".into(),
    }
}
#[allow(clippy::type_complexity)]
fn fn_defs(
    s: &str,
) -> Vec<(
    String,
    usize,
    usize,
    Vec<(String, frontend::Type)>,
    frontend::Type,
)> {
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
fn parse_type_text(ttext: &str) -> frontend::Type {
    let t = ttext.trim();
    if let Some(inner) = t
        .strip_prefix("Tensor<")
        .or_else(|| t.strip_prefix("Тензор<"))
        .and_then(|s| s.strip_suffix('>'))
    {
        let mut dims = Vec::new();
        if let Some(b_start) = inner.find('[') {
            if let Some(b_end) = inner[b_start..].find(']') {
                for part in inner[b_start + 1..b_start + b_end].split(',') {
                    if let Ok(d) = part.trim().parse::<usize>() {
                        dims.push(d);
                    }
                }
            }
        }
        let (r, c) = (
            dims.first().copied().unwrap_or(0),
            dims.get(1).copied().unwrap_or(0),
        );
        if inner.starts_with("bf16") || inner.starts_with("бф16") {
            return frontend::Type::TensorBF16(r, c);
        } else if inner.starts_with("f16") || inner.starts_with("бодит16") {
            return frontend::Type::TensorFP16(r, c);
        }
        return frontend::Type::Tensor(r, c);
    }
    if let Some(inner) = t.strip_prefix("Array<").and_then(|s| s.strip_suffix('>')) {
        return frontend::Type::Array(inner.trim().parse::<usize>().unwrap_or(0));
    }
    match t {
        "i8" | "бүхэл8" => frontend::Type::I8,
        "i16" | "бүхэл16" => frontend::Type::I16,
        "i32" | "бүхэл32" => frontend::Type::I32,
        "i64" | "бүхэл64" => frontend::Type::I64,
        "u8" | "бүхэл8у" => frontend::Type::U8,
        "u16" | "бүхэл16у" => frontend::Type::U16,
        "u32" | "бүхэл32у" => frontend::Type::U32,
        "u64" | "бүхэл64у" => frontend::Type::U64,
        "f16" | "бодит16" => frontend::Type::F16,
        "f32" | "бодит32" => frontend::Type::F32,
        "f64" | "бодит64" => frontend::Type::F64,
        "bf16" | "бф16" => frontend::Type::BF16,
        "bool" | "логик" => frontend::Type::Bool,
        "string" | "мөр" => frontend::Type::String,
        _ => frontend::Type::Unit,
    }
}
fn signature_of(
    s: &str,
    tokens: &[frontend::Token],
    mut i: usize,
) -> (Vec<(String, frontend::Type)>, frontend::Type) {
    let mut params = Vec::new();
    if i >= tokens.len() || tokens[i].kind != frontend::TokenKind::Symbol('(') {
        return (params, frontend::Type::Unit);
    }
    i += 1;
    while i < tokens.len() && tokens[i].kind != frontend::TokenKind::Symbol(')') {
        if let frontend::TokenKind::Word(pn) = &tokens[i].kind {
            let pname = pn.clone();
            i += 1;
            if i < tokens.len() && tokens[i].kind == frontend::TokenKind::Symbol(':') {
                i += 1;
            }
            let mut ttext = String::new();
            let mut depth = 0usize;
            while i < tokens.len() {
                match &tokens[i].kind {
                    frontend::TokenKind::Symbol(',') | frontend::TokenKind::Symbol(')')
                        if depth == 0 =>
                    {
                        break
                    }
                    frontend::TokenKind::Symbol('<') => {
                        depth += 1;
                        ttext.push('<');
                        i += 1;
                    }
                    frontend::TokenKind::Symbol('>') => {
                        depth = depth.saturating_sub(1);
                        ttext.push('>');
                        i += 1;
                    }
                    frontend::TokenKind::Symbol(',') => {
                        ttext.push(',');
                        i += 1;
                    }
                    frontend::TokenKind::Symbol('[') | frontend::TokenKind::Symbol(']') => {
                        ttext.push_str(&s[tokens[i].span.start..tokens[i].span.end]);
                        i += 1;
                    }
                    frontend::TokenKind::Word(w) => {
                        ttext.push_str(w);
                        i += 1;
                    }
                    frontend::TokenKind::Number(n) => {
                        ttext.push_str(n);
                        i += 1;
                    }
                    _ => {
                        i += 1;
                    }
                }
            }
            params.push((pname, parse_type_text(&ttext)));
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
    let mut result = frontend::Type::Unit;
    if i < tokens.len() && tokens[i].kind == frontend::TokenKind::Arrow {
        i += 1;
        let mut ttext = String::new();
        let mut depth = 0usize;
        while i < tokens.len() && tokens[i].kind != frontend::TokenKind::Symbol('{') {
            match &tokens[i].kind {
                frontend::TokenKind::Symbol('<') => {
                    depth += 1;
                    ttext.push('<');
                    i += 1;
                }
                frontend::TokenKind::Symbol('>') => {
                    depth = depth.saturating_sub(1);
                    ttext.push('>');
                    i += 1;
                }
                frontend::TokenKind::Symbol(',') if depth > 0 => {
                    ttext.push(',');
                    i += 1;
                }
                frontend::TokenKind::Symbol('[') | frontend::TokenKind::Symbol(']') => {
                    ttext.push_str(&s[tokens[i].span.start..tokens[i].span.end]);
                    i += 1;
                }
                frontend::TokenKind::Word(w) => {
                    ttext.push_str(w);
                    i += 1;
                }
                frontend::TokenKind::Number(n) => {
                    ttext.push_str(n);
                    i += 1;
                }
                _ => {
                    break;
                }
            }
        }
        result = parse_type_text(&ttext);
    }
    (params, result)
}
fn local_binding_type(s: &str, tokens: &[frontend::Token], target: &str) -> Option<frontend::Type> {
    let mut i = 0;
    while i + 2 < tokens.len() {
        if matches!(&tokens[i].kind, TokenKind::Word(k) if k == "let") {
            let mut j = i + 1;
            if matches!(tokens.get(j).map(|t| &t.kind), Some(TokenKind::Word(k)) if k == "mut") {
                j += 1;
            }
            if matches!(tokens.get(j).map(|t| &t.kind), Some(TokenKind::Word(n)) if n == target)
                && matches!(
                    tokens.get(j + 1).map(|t| &t.kind),
                    Some(TokenKind::Symbol(':'))
                )
            {
                let mut k = j + 2;
                let mut ttext = String::new();
                while k < tokens.len()
                    && !matches!(
                        tokens[k].kind,
                        TokenKind::Symbol('=') | TokenKind::Symbol(';')
                    )
                {
                    ttext.push_str(&s[tokens[k].span.start..tokens[k].span.end]);
                    k += 1;
                }
                return Some(parse_type_text(&ttext));
            }
        }
        i += 1;
    }
    None
}
fn query(method: &str, s: &str, p: &Value, u: bool) -> Option<Value> {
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
    if method == "textDocument/documentSymbol" {
        let mut syms = Vec::new();
        let mut idx = 0;
        while idx + 1 < tokens.len() {
            let kind_num = match &tokens[idx].kind {
                TokenKind::Word(k) if k == "fn" => Some(12),
                TokenKind::Word(k) if k == "struct" => Some(23),
                TokenKind::Word(k) if k == "enum" => Some(10),
                TokenKind::Word(k) if k == "trait" => Some(11),
                _ => None,
            };
            if let (Some(sk), TokenKind::Word(_)) = (kind_num, &tokens[idx + 1].kind) {
                let nt = &tokens[idx + 1];
                let r = range(s, nt.span.start, nt.span.end, u);
                syms.push(json!({
                    "name": &s[nt.span.start..nt.span.end],
                    "kind": sk,
                    "range": r,
                    "selectionRange": r,
                }));
                idx += 2;
            } else {
                idx += 1;
            }
        }
        return Some(json!(syms));
    }
    if method == "textDocument/completion" {
        let mut items: Vec<Value> = defs
            .iter()
            .map(|t| json!({"label":&s[t.span.start..t.span.end],"kind":3}))
            .collect();
        for kw in [
            "fn",
            "функц",
            "let",
            "хувьсагч",
            "mut",
            "өөрчлөгдөх",
            "return",
            "буцаах",
            "if",
            "хэрэв",
            "else",
            "үгүйбол",
            "while",
            "зуур",
            "for",
            "бүр",
            "loop",
            "давтах",
            "struct",
            "бүтэц",
            "enum",
            "тоочилт",
            "trait",
            "шинж",
            "impl",
            "хэрэгжүүлэх",
            "import",
            "импорт",
            "Tensor",
            "Тензор",
            "print",
            "хэвлэх",
            "grad",
            "уламжлал",
        ] {
            items.push(json!({"label": kw, "kind": 14}));
        }
        return Some(json!(items));
    }
    if method == "textDocument/hover" {
        let i = offset(s, &p["position"], u)?;
        let defs2 = fn_defs(s);
        // hover on definition or call
        let tok = tokens
            .iter()
            .find(|t| t.span.start <= i && i < t.span.end)?;
        let tok_text = &s[tok.span.start..tok.span.end];
        if let Some((name, _ds, _de, params, result)) = defs2
            .iter()
            .find(|(n, a, b, _, _)| *a <= i && i < *b || n == tok_text)
        {
            let sig = format!(
                "fn {}({}) -> {}",
                name,
                params
                    .iter()
                    .map(|(pn, pt)| format!("{}: {}", pn, type_label(pt)))
                    .collect::<Vec<_>>()
                    .join(", "),
                type_label(result)
            );
            return Some(
                json!({"contents":{"kind":"markdown","value":sig},"range":range(s,tok.span.start,tok.span.end,u)}),
            );
        }
        if let Some(ty) = local_binding_type(s, &tokens, tok_text) {
            return Some(json!({
                "contents": {"kind": "markdown", "value": format!("let {tok_text}: {}", type_label(&ty))},
                "range": range(s, tok.span.start, tok.span.end, u)
            }));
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
        // find enclosing call: last '(' before i with word before it
        let mut call_name: Option<String> = None;
        let active: usize;
        for w in tokens.windows(2) {
            if w[1].kind == TokenKind::Symbol('(') && w[1].span.start < i {
                if let TokenKind::Word(n) = &w[0].kind {
                    call_name = Some(n.clone());
                }
            }
        }
        // count commas inside the innermost open paren before i
        {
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
            active = commas;
        }
        let name = call_name?;
        let defs2 = fn_defs(s);
        let (_, _, _, params, result) = defs2.iter().find(|(n, _, _, _, _)| *n == name)?;
        let label = format!(
            "{}({}) -> {}",
            name,
            params
                .iter()
                .map(|(pn, pt)| format!("{}: {}", pn, type_label(pt)))
                .collect::<Vec<_>>()
                .join(", "),
            type_label(result)
        );
        return Some(
            json!({"signatures":[{"label":label,"parameters":params.iter().map(|(pn, pt)| json!({"label":format!("{}: {}", pn, type_label(pt))})).collect::<Vec<_>>()}],"activeSignature":0,"activeParameter":active}),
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
    let i = offset(s, &p["position"], u)?;
    let token = tokens.windows(2).find(|w| {
        w[0].span.start <= i && i < w[0].span.end && w[1].kind == TokenKind::Symbol('(')
    })?;
    let d = defs.iter().find(|d| d.kind == token[0].kind)?;
    Some(json!({"uri":p["textDocument"]["uri"],"range":range(s,d.span.start,d.span.end,u)}))
}
fn main() -> Result<()> {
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
    c.initialize_finish(id,json!({"capabilities":{"positionEncoding":if u{"utf-8"}else{"utf-16"},"textDocumentSync":2,"definitionProvider":true,"completionProvider":{},"documentFormattingProvider":true,"documentSymbolProvider":true,"hoverProvider":true,"referencesProvider":true,"renameProvider":{"prepareProvider":true},"signatureHelpProvider":{"triggerCharacters":[",","("]},"semanticTokensProvider":{"legend":{"tokenTypes":["keyword","string","number","variable"],"tokenModifiers":[]},"full":true},"documentFormattingOptions":{},"codeActionProvider":true}}))?;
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
                    | "textDocument/documentSymbol"
                    | "textDocument/hover"
                    | "textDocument/references"
                    | "textDocument/rename"
                    | "textDocument/prepareRename"
                    | "textDocument/signatureHelp"
                    | "textDocument/semanticTokens/full" => Response::new_ok(
                        r.id,
                        r.params["textDocument"]["uri"]
                            .as_str()
                            .and_then(|uri| docs.get(uri))
                            .and_then(|(_, s)| query(&r.method, s, &r.params, u)),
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
}
