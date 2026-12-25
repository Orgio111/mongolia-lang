//! Automated stdio JSON-RPC integration tests for `mn-lsp` and `mn-dap`.
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

fn write_frame(w: &mut impl Write, val: &Value) {
    let body = serde_json::to_vec(val).unwrap();
    write!(w, "Content-Length: {}\r\n\r\n", body.len()).unwrap();
    w.write_all(&body).unwrap();
    w.flush().unwrap();
}

fn read_frame(r: &mut impl BufRead) -> Value {
    let mut len = 0usize;
    loop {
        let mut line = String::new();
        let n = r.read_line(&mut line).unwrap();
        assert!(n > 0, "unexpected EOF reading JSON-RPC frame");
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.trim().eq_ignore_ascii_case("Content-Length") {
                len = v.trim().parse().unwrap();
            }
        }
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).unwrap();
    serde_json::from_slice(&buf).unwrap()
}

fn wait_for_id(r: &mut impl BufRead, id: i64) -> Value {
    loop {
        let msg = read_frame(r);
        if msg["id"].as_i64() == Some(id) {
            return msg;
        }
    }
}

fn wait_for_dap_event(r: &mut impl BufRead, event: &str) -> Value {
    loop {
        let msg = read_frame(r);
        if msg["type"] == "event" && msg["event"] == event {
            return msg;
        }
    }
}

fn wait_for_dap_resp(r: &mut impl BufRead, req_seq: i64) -> Value {
    loop {
        let msg = read_frame(r);
        if msg["type"] == "response" && msg["request_seq"].as_i64() == Some(req_seq) {
            return msg;
        }
    }
}

#[test]
fn lsp_stdio_diagnostics_hover_symbol_completion_and_format() {
    let bin = env!("CARGO_BIN_EXE_mn-lsp");
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn mn-lsp");
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    write_frame(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": { "capabilities": {} }
        }),
    );
    let init = wait_for_id(&mut stdout, 1);
    assert_eq!(
        init["result"]["capabilities"]["documentSymbolProvider"],
        true
    );
    write_frame(
        &mut stdin,
        &json!({"jsonrpc": "2.0", "method": "initialized", "params": {}}),
    );

    let src = "struct Pair { a: i64 }\nfn mat_id(x: Tensor<f64, [4, 8]>) -> Tensor<f64, [4, 8]> {\n    return x;\n}\nfn main() {\n    let y = mat_id;\n}\n";
    let uri = "file:///tmp/demo.mn";
    write_frame(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0", "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": uri, "languageId": "mn", "version": 1, "text": src } }
        }),
    );
    let _diag = read_frame(&mut stdout);

    // Document symbols
    write_frame(
        &mut stdin,
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "textDocument/documentSymbol", "params": { "textDocument": { "uri": uri } } }),
    );
    let syms = wait_for_id(&mut stdout, 2);
    let names: Vec<&str> = syms["result"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["name"].as_str().unwrap())
        .collect();
    assert!(
        names.contains(&"Pair") && names.contains(&"mat_id") && names.contains(&"main"),
        "syms={names:?}"
    );

    // Hover on mat_id shows exact tensor shape [4,8]
    write_frame(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0", "id": 3, "method": "textDocument/hover",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 1, "character": 4 } }
        }),
    );
    let hover = wait_for_id(&mut stdout, 3);
    let md = hover["result"]["contents"]["value"].as_str().unwrap();
    assert!(md.contains("Tensor<f64,[4,8]>"), "unexpected hover: {md}");

    // Bilingual completion
    write_frame(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0", "id": 4, "method": "textDocument/completion",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 0, "character": 0 } }
        }),
    );
    let comp = wait_for_id(&mut stdout, 4);
    let labels: Vec<&str> = comp["result"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["label"].as_str().unwrap())
        .collect();
    assert!(labels.contains(&"fn") && labels.contains(&"функц") && labels.contains(&"mat_id"));

    // Diagnostics on invalid doc
    let bad_uri = "file:///tmp/bad.mn";
    write_frame(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0", "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": bad_uri, "languageId": "mn", "version": 1, "text": "fn main() { let x: i64 = \"oops\"; }\n" } }
        }),
    );
    let bad_diag = read_frame(&mut stdout);
    assert_eq!(bad_diag["method"], "textDocument/publishDiagnostics");
    assert!(!bad_diag["params"]["diagnostics"]
        .as_array()
        .unwrap()
        .is_empty());

    // Shutdown + exit
    write_frame(
        &mut stdin,
        &json!({ "jsonrpc": "2.0", "id": 5, "method": "shutdown", "params": null }),
    );
    let _ = wait_for_id(&mut stdout, 5);
    write_frame(
        &mut stdin,
        &json!({ "jsonrpc": "2.0", "method": "exit", "params": null }),
    );
    assert!(child.wait().unwrap().success());
}

#[test]
fn dap_stdio_breakpoint_step_stack_and_variables() {
    let tmp = std::env::temp_dir().join(format!("mn-dap-test-{}.mn", std::process::id()));
    std::fs::write(
        &tmp,
        "fn main() {\n    let a: i64 = 10;\n    let b: i64 = a + 32;\n    print(b);\n}\n",
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_mn-dap");
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn mn-dap");
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    write_frame(
        &mut stdin,
        &json!({ "seq": 1, "type": "request", "command": "initialize", "arguments": {} }),
    );
    assert_eq!(wait_for_dap_resp(&mut stdout, 1)["success"], true);
    let _ = wait_for_dap_event(&mut stdout, "initialized");

    write_frame(
        &mut stdin,
        &json!({
            "seq": 2, "type": "request", "command": "setBreakpoints",
            "arguments": { "source": { "path": tmp.to_string_lossy() }, "breakpoints": [{ "line": 3 }] }
        }),
    );
    let bp = wait_for_dap_resp(&mut stdout, 2);
    assert_eq!(bp["body"]["breakpoints"][0]["verified"], true);

    write_frame(
        &mut stdin,
        &json!({
            "seq": 3, "type": "request", "command": "launch",
            "arguments": { "program": tmp.to_string_lossy(), "stopOnEntry": false }
        }),
    );
    assert_eq!(wait_for_dap_resp(&mut stdout, 3)["success"], true);

    write_frame(
        &mut stdin,
        &json!({ "seq": 4, "type": "request", "command": "configurationDone" }),
    );
    assert_eq!(wait_for_dap_resp(&mut stdout, 4)["success"], true);
    let stopped = wait_for_dap_event(&mut stdout, "stopped");
    assert_eq!(stopped["body"]["reason"], "breakpoint");

    write_frame(
        &mut stdin,
        &json!({ "seq": 5, "type": "request", "command": "threads" }),
    );
    assert_eq!(
        wait_for_dap_resp(&mut stdout, 5)["body"]["threads"][0]["id"],
        1
    );

    write_frame(
        &mut stdin,
        &json!({ "seq": 6, "type": "request", "command": "stackTrace", "arguments": { "threadId": 1 } }),
    );
    let st = wait_for_dap_resp(&mut stdout, 6);
    assert_eq!(st["body"]["stackFrames"][0]["line"], 3);

    write_frame(
        &mut stdin,
        &json!({ "seq": 7, "type": "request", "command": "scopes", "arguments": { "frameId": 1 } }),
    );
    assert_eq!(
        wait_for_dap_resp(&mut stdout, 7)["body"]["scopes"][0]["name"],
        "Locals"
    );

    write_frame(
        &mut stdin,
        &json!({ "seq": 8, "type": "request", "command": "variables", "arguments": { "variablesReference": 1 } }),
    );
    let vars = wait_for_dap_resp(&mut stdout, 8);
    assert!(vars["body"]["variables"].is_array());

    write_frame(
        &mut stdin,
        &json!({ "seq": 9, "type": "request", "command": "next", "arguments": { "threadId": 1 } }),
    );
    assert_eq!(wait_for_dap_resp(&mut stdout, 9)["success"], true);
    let _stepped = wait_for_dap_event(&mut stdout, "stopped");

    write_frame(
        &mut stdin,
        &json!({ "seq": 10, "type": "request", "command": "continue", "arguments": { "threadId": 1 } }),
    );
    assert_eq!(wait_for_dap_resp(&mut stdout, 10)["success"], true);
    let out_ev = wait_for_dap_event(&mut stdout, "output");
    assert_eq!(out_ev["body"]["output"], "42\n");
    let _term = wait_for_dap_event(&mut stdout, "terminated");

    write_frame(
        &mut stdin,
        &json!({ "seq": 11, "type": "request", "command": "disconnect" }),
    );
    assert_eq!(wait_for_dap_resp(&mut stdout, 11)["success"], true);
    assert!(child.wait().unwrap().success());
    let _ = std::fs::remove_file(&tmp);
}
