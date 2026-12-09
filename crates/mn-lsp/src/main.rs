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
    if method == "textDocument/completion" {
        return Some(json!(defs
            .iter()
            .map(|t| json!({"label":&s[t.span.start..t.span.end],"kind":3}))
            .collect::<Vec<_>>()));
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
    c.initialize_finish(id,json!({"capabilities":{"positionEncoding":if u{"utf-8"}else{"utf-16"},"textDocumentSync":2,"definitionProvider":true,"completionProvider":{},"documentFormattingProvider":true}}))?;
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
                    | "textDocument/formatting" => Response::new_ok(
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
