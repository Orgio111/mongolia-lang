//! Standards-compliant JSON-RPC 2.0 Debug Adapter Protocol (DAP) server
//! backed by `mn_core::engine::machine::Executable::execute_traced_locals`.

use mn_core::{engine, frontend};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    fs,
    io::{self, BufRead, Write},
    path::Path,
};

const MAX_DAP_FRAME: usize = 4 * 1024 * 1024;
const MAX_TRACE_STEPS: usize = 4096;

#[derive(Clone, Debug)]
struct TraceStep {
    func_idx: usize,
    block_idx: usize,
    pc: usize,
    line: usize,
    col: usize,
    locals: Vec<String>,
}

struct Session {
    program_path: String,
    program_name: String,
    trace: Vec<TraceStep>,
    output: String,
    cursor: usize,
    breakpoints: HashMap<String, HashSet<usize>>,
    seq: u64,
    terminated: bool,
}

impl Session {
    fn new() -> Self {
        Self {
            program_path: String::new(),
            program_name: String::new(),
            trace: Vec::new(),
            output: String::new(),
            cursor: 0,
            breakpoints: HashMap::new(),
            seq: 1,
            terminated: false,
        }
    }

    fn next_seq(&mut self) -> u64 {
        let s = self.seq;
        self.seq += 1;
        s
    }

    fn launch(&mut self, program: &str) -> Result<(), String> {
        let src = fs::read_to_string(program).map_err(|e| format!("{program}: {e}"))?;
        let image = frontend::parse(&src)
            .and_then(|p| engine::validate(&p)?.mir()?.compile(false))
            .map_err(|e| format!("{} {}", e.code, e.detail))?;
        let mut steps = Vec::new();
        let (output, _) = image
            .execute_traced_locals(Default::default(), |f, b, i, span, locals| {
                if steps.len() >= MAX_TRACE_STEPS {
                    return;
                }
                let start = span.start.min(src.len());
                let prefix = &src[..start];
                let line = prefix.bytes().filter(|&x| x == b'\n').count() + 1;
                let col = prefix.rsplit('\n').next().unwrap_or("").chars().count() + 1;
                steps.push(TraceStep {
                    func_idx: f,
                    block_idx: b,
                    pc: i,
                    line,
                    col,
                    locals: locals.to_vec(),
                });
            })
            .map_err(|e| format!("{} {}", e.error.code, e.error.detail))?;
        self.program_path = program.to_string();
        self.program_name = Path::new(program)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(program)
            .to_string();
        self.trace = steps;
        self.output = output;
        self.cursor = 0;
        self.terminated = self.trace.is_empty();
        Ok(())
    }

    fn has_breakpoint(&self, line: usize) -> bool {
        self.breakpoints.values().any(|set| set.contains(&line))
    }

    fn current(&self) -> Option<&TraceStep> {
        self.trace.get(self.cursor)
    }

    fn step_in(&mut self) -> bool {
        if self.cursor + 1 < self.trace.len() {
            self.cursor += 1;
            true
        } else {
            self.terminated = true;
            false
        }
    }

    fn next_line(&mut self) -> bool {
        let Some(cur_line) = self.current().map(|t| t.line) else {
            self.terminated = true;
            return false;
        };
        while self.cursor + 1 < self.trace.len() {
            self.cursor += 1;
            if self.trace[self.cursor].line != cur_line {
                return true;
            }
        }
        self.terminated = true;
        false
    }

    fn continue_exec(&mut self) -> bool {
        while self.cursor + 1 < self.trace.len() {
            self.cursor += 1;
            if self.has_breakpoint(self.trace[self.cursor].line) {
                return true;
            }
        }
        self.terminated = true;
        false
    }
}

fn read_dap_message(reader: &mut impl BufRead) -> io::Result<Option<Value>> {
    let mut content_length: Option<usize> = None;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.trim().eq_ignore_ascii_case("Content-Length") {
                let len = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                if len > MAX_DAP_FRAME {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "DAP frame exceeds size limit",
                    ));
                }
                content_length = Some(len);
            }
        }
    }
    let len = content_length.ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "missing Content-Length header")
    })?;
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body)?;
    let val =
        serde_json::from_slice(&body).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(Some(val))
}

fn write_dap_message(writer: &mut impl Write, value: &Value) -> io::Result<()> {
    let body =
        serde_json::to_vec(value).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    write!(writer, "Content-Length: {}\r\n\r\n", body.len())?;
    writer.write_all(&body)?;
    writer.flush()
}

fn reply(
    session: &mut Session,
    req: &Value,
    success: bool,
    body: Value,
    message: Option<&str>,
) -> Value {
    let cmd = req["command"].as_str().unwrap_or("");
    let req_seq = req["seq"].as_u64().unwrap_or(0);
    let mut obj = json!({
        "seq": session.next_seq(),
        "type": "response",
        "request_seq": req_seq,
        "success": success,
        "command": cmd,
        "body": body,
    });
    if let Some(m) = message {
        obj["message"] = json!(m);
    }
    obj
}

fn event(session: &mut Session, name: &str, body: Value) -> Value {
    json!({
        "seq": session.next_seq(),
        "type": "event",
        "event": name,
        "body": body,
    })
}

/// Run the JSON-RPC 2.0 DAP session over generic `BufRead` / `Write` streams.
pub fn run_dap<R: BufRead, W: Write>(mut reader: R, mut writer: W) -> Result<(), String> {
    let mut session = Session::new();
    while let Some(msg) = read_dap_message(&mut reader).map_err(|e| e.to_string())? {
        let cmd = msg["command"].as_str().unwrap_or("");
        let args = &msg["arguments"];
        match cmd {
            "initialize" => {
                let resp = reply(
                    &mut session,
                    &msg,
                    true,
                    json!({
                        "supportsConfigurationDoneRequest": true,
                        "supportTerminateDebuggee": true,
                        "supportsStepInTargetsRequest": false
                    }),
                    None,
                );
                write_dap_message(&mut writer, &resp).map_err(|e| e.to_string())?;
                let ev = event(&mut session, "initialized", json!({}));
                write_dap_message(&mut writer, &ev).map_err(|e| e.to_string())?;
            }
            "launch" => {
                let program = args["program"].as_str().unwrap_or("");
                match session.launch(program) {
                    Ok(()) => {
                        let resp = reply(&mut session, &msg, true, json!({}), None);
                        write_dap_message(&mut writer, &resp).map_err(|e| e.to_string())?;
                    }
                    Err(e) => {
                        let resp = reply(&mut session, &msg, false, json!({}), Some(&e));
                        write_dap_message(&mut writer, &resp).map_err(|e| e.to_string())?;
                    }
                }
            }
            "setBreakpoints" => {
                let source_path = args["source"]["path"].as_str().unwrap_or("").to_string();
                let mut lines = HashSet::new();
                let mut verified = Vec::new();
                if let Some(arr) = args["breakpoints"].as_array() {
                    for bp in arr {
                        if let Some(line) = bp["line"].as_u64() {
                            lines.insert(line as usize);
                            verified.push(json!({"verified": true, "line": line}));
                        }
                    }
                }
                session.breakpoints.insert(source_path, lines);
                let resp = reply(
                    &mut session,
                    &msg,
                    true,
                    json!({"breakpoints": verified}),
                    None,
                );
                write_dap_message(&mut writer, &resp).map_err(|e| e.to_string())?;
            }
            "configurationDone" => {
                let resp = reply(&mut session, &msg, true, json!({}), None);
                write_dap_message(&mut writer, &resp).map_err(|e| e.to_string())?;
                let ev = if session.terminated {
                    event(&mut session, "terminated", json!({}))
                } else {
                    event(
                        &mut session,
                        "stopped",
                        json!({"reason": "entry", "threadId": 1, "allThreadsStopped": true}),
                    )
                };
                write_dap_message(&mut writer, &ev).map_err(|e| e.to_string())?;
            }
            "threads" => {
                let resp = reply(
                    &mut session,
                    &msg,
                    true,
                    json!({"threads": [{"id": 1, "name": "main"}]}),
                    None,
                );
                write_dap_message(&mut writer, &resp).map_err(|e| e.to_string())?;
            }
            "stackTrace" => {
                let frames = if let Some(st) = session.current() {
                    vec![json!({
                        "id": 1,
                        "name": format!("fn#{} block#{} pc={}", st.func_idx, st.block_idx, st.pc),
                        "source": { "name": session.program_name, "path": session.program_path },
                        "line": st.line,
                        "column": st.col
                    })]
                } else {
                    vec![]
                };
                let resp = reply(
                    &mut session,
                    &msg,
                    true,
                    json!({"stackFrames": frames, "totalFrames": frames.len()}),
                    None,
                );
                write_dap_message(&mut writer, &resp).map_err(|e| e.to_string())?;
            }
            "scopes" => {
                let resp = reply(
                    &mut session,
                    &msg,
                    true,
                    json!({"scopes": [{"name": "Locals", "variablesReference": 1, "expensive": false}]}),
                    None,
                );
                write_dap_message(&mut writer, &resp).map_err(|e| e.to_string())?;
            }
            "variables" => {
                let vars: Vec<Value> = session
                    .current()
                    .map(|st| {
                        st.locals
                            .iter()
                            .enumerate()
                            .map(|(i, val)| {
                                json!({
                                    "name": format!("${i}"),
                                    "value": val,
                                    "variablesReference": 0
                                })
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let resp = reply(&mut session, &msg, true, json!({"variables": vars}), None);
                write_dap_message(&mut writer, &resp).map_err(|e| e.to_string())?;
            }
            "next" => {
                let stopped = session.next_line();
                let resp = reply(&mut session, &msg, true, json!({}), None);
                write_dap_message(&mut writer, &resp).map_err(|e| e.to_string())?;
                let ev = if stopped {
                    event(
                        &mut session,
                        "stopped",
                        json!({"reason": "step", "threadId": 1, "allThreadsStopped": true}),
                    )
                } else {
                    let out_body = json!({"category": "stdout", "output": session.output});
                    let out_ev = event(&mut session, "output", out_body);
                    write_dap_message(&mut writer, &out_ev).map_err(|e| e.to_string())?;
                    event(&mut session, "terminated", json!({}))
                };
                write_dap_message(&mut writer, &ev).map_err(|e| e.to_string())?;
            }
            "stepIn" => {
                let stopped = session.step_in();
                let resp = reply(&mut session, &msg, true, json!({}), None);
                write_dap_message(&mut writer, &resp).map_err(|e| e.to_string())?;
                let ev = if stopped {
                    event(
                        &mut session,
                        "stopped",
                        json!({"reason": "step", "threadId": 1, "allThreadsStopped": true}),
                    )
                } else {
                    let out_body = json!({"category": "stdout", "output": session.output});
                    let out_ev = event(&mut session, "output", out_body);
                    write_dap_message(&mut writer, &out_ev).map_err(|e| e.to_string())?;
                    event(&mut session, "terminated", json!({}))
                };
                write_dap_message(&mut writer, &ev).map_err(|e| e.to_string())?;
            }
            "continue" => {
                let hit = session.continue_exec();
                let resp = reply(
                    &mut session,
                    &msg,
                    true,
                    json!({"allThreadsContinued": true}),
                    None,
                );
                write_dap_message(&mut writer, &resp).map_err(|e| e.to_string())?;
                let ev = if hit {
                    event(
                        &mut session,
                        "stopped",
                        json!({"reason": "breakpoint", "threadId": 1, "allThreadsStopped": true}),
                    )
                } else {
                    let out_body = json!({"category": "stdout", "output": session.output});
                    let out_ev = event(&mut session, "output", out_body);
                    write_dap_message(&mut writer, &out_ev).map_err(|e| e.to_string())?;
                    event(&mut session, "terminated", json!({}))
                };
                write_dap_message(&mut writer, &ev).map_err(|e| e.to_string())?;
            }
            "disconnect" => {
                let resp = reply(&mut session, &msg, true, json!({}), None);
                write_dap_message(&mut writer, &resp).map_err(|e| e.to_string())?;
                break;
            }
            _ => {
                let resp = reply(
                    &mut session,
                    &msg,
                    false,
                    json!({}),
                    Some("unsupported DAP command"),
                );
                write_dap_message(&mut writer, &resp).map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(())
}

pub fn run_stdio() -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_dap(stdin.lock(), stdout.lock())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode(v: &Value) -> Vec<u8> {
        let body = serde_json::to_vec(v).unwrap();
        let mut out = format!("Content-Length: {}\r\n\r\n", body.len()).into_bytes();
        out.extend(body);
        out
    }

    fn decode_all(bytes: &[u8]) -> Vec<Value> {
        let mut cur = io::Cursor::new(bytes);
        let mut msgs = Vec::new();
        while let Some(v) = read_dap_message(&mut cur).unwrap() {
            msgs.push(v);
        }
        msgs
    }

    #[test]
    fn dap_full_json_rpc_session() {
        let prog = std::env::temp_dir().join(format!("mn-dap-test-{}.mn", std::process::id()));
        fs::write(
            &prog,
            "fn main() {\n    let a: i64 = 10;\n    let b: i64 = 32;\n    print(a + b);\n}\n",
        )
        .unwrap();
        let mut input = Vec::new();
        let reqs = vec![
            json!({"seq":1,"type":"request","command":"initialize","arguments":{"adapterID":"mn"}}),
            json!({"seq":2,"type":"request","command":"launch","arguments":{"program":prog.to_str().unwrap()}}),
            json!({"seq":3,"type":"request","command":"setBreakpoints","arguments":{"source":{"path":prog.to_str().unwrap()},"breakpoints":[{"line":4}]}}),
            json!({"seq":4,"type":"request","command":"configurationDone"}),
            json!({"seq":5,"type":"request","command":"threads"}),
            json!({"seq":6,"type":"request","command":"stackTrace","arguments":{"threadId":1}}),
            json!({"seq":7,"type":"request","command":"scopes","arguments":{"frameId":1}}),
            json!({"seq":8,"type":"request","command":"variables","arguments":{"variablesReference":1}}),
            json!({"seq":9,"type":"request","command":"stepIn","arguments":{"threadId":1}}),
            json!({"seq":10,"type":"request","command":"next","arguments":{"threadId":1}}),
            json!({"seq":11,"type":"request","command":"continue","arguments":{"threadId":1}}),
            json!({"seq":12,"type":"request","command":"disconnect"}),
        ];
        for r in reqs {
            input.extend(encode(&r));
        }
        let mut output = Vec::new();
        run_dap(io::Cursor::new(input), &mut output).unwrap();
        let _ = fs::remove_file(&prog);

        let msgs = decode_all(&output);
        let resp_ok = |cmd: &str| {
            msgs.iter()
                .find(|m| m["type"] == "response" && m["command"] == cmd)
                .unwrap_or_else(|| panic!("missing response for {cmd}"))
        };
        assert_eq!(resp_ok("initialize")["success"], true);
        assert_eq!(resp_ok("launch")["success"], true);
        assert_eq!(
            resp_ok("setBreakpoints")["body"]["breakpoints"][0]["verified"],
            true
        );
        assert_eq!(resp_ok("configurationDone")["success"], true);
        assert_eq!(resp_ok("threads")["body"]["threads"][0]["name"], "main");
        assert!(!resp_ok("stackTrace")["body"]["stackFrames"]
            .as_array()
            .unwrap()
            .is_empty());
        assert_eq!(resp_ok("scopes")["body"]["scopes"][0]["name"], "Locals");
        assert!(resp_ok("variables")["body"]["variables"].is_array());
        assert_eq!(resp_ok("stepIn")["success"], true);
        assert_eq!(resp_ok("next")["success"], true);
        assert_eq!(resp_ok("continue")["success"], true);
        assert_eq!(resp_ok("disconnect")["success"], true);
    }
}
