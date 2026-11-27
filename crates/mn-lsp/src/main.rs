#![forbid(unsafe_code)]
use lsp_server::{Connection, Message, Notification, Response};
use mn_core::{
    diagnostics, engine,
    frontend::{self, TokenKind},
};
use serde_json::{json, Value};
use std::collections::HashMap;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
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
    let (c, threads) = Connection::stdio();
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
