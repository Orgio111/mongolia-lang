#![forbid(unsafe_code)]
//! Debug Adapter Protocol (DAP) stdio server for Mongolia (`.mn`).
//! Supports: initialize, setBreakpoints, launch, configurationDone, threads,
//! stackTrace, scopes, variables, next, stepIn, continue, disconnect.

use mn_core::{engine, frontend};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::io::{self, BufRead, Write};

#[derive(Clone, Debug)]
struct TraceStep {
    fn_id: usize,
    block_id: usize,
    pc: usize,
    line: usize,
    locals: Vec<String>,
}

struct DapState {
    breakpoints: BTreeSet<usize>,
    program_path: String,
    steps: Vec<TraceStep>,
    cursor: Option<usize>,
    output: String,
    launched: bool,
    stop_on_entry: bool,
    seq: i64,
}

impl DapState {
    fn new() -> Self {
        Self {
            breakpoints: BTreeSet::new(),
            program_path: String::new(),
            steps: Vec::new(),
            cursor: None,
            output: String::new(),
            launched: false,
            stop_on_entry: false,
            seq: 1,
        }
    }

    fn next_seq(&mut self) -> i64 {
        let s = self.seq;
        self.seq += 1;
        s
    }

    fn send(&mut self, out: &mut impl Write, mut msg: Value) -> io::Result<()> {
        msg["seq"] = json!(self.next_seq());
        let body = serde_json::to_vec(&msg).unwrap_or_default();
        write!(out, "Content-Length: {}\r\n\r\n", body.len())?;
        out.write_all(&body)?;
        out.flush()
    }

    fn reply(
        &mut self,
        out: &mut impl Write,
        req_seq: i64,
        cmd: &str,
        body: Value,
    ) -> io::Result<()> {
        self.send(
            out,
            json!({
                "type": "response",
                "request_seq": req_seq,
                "success": true,
                "command": cmd,
                "body": body,
            }),
        )
    }

    fn reply_err(
        &mut self,
        out: &mut impl Write,
        req_seq: i64,
        cmd: &str,
        message: &str,
    ) -> io::Result<()> {
        self.send(
            out,
            json!({
                "type": "response",
                "request_seq": req_seq,
                "success": false,
                "command": cmd,
                "message": message,
            }),
        )
    }

    fn event(&mut self, out: &mut impl Write, name: &str, body: Value) -> io::Result<()> {
        self.send(
            out,
            json!({
                "type": "event",
                "event": name,
                "body": body,
            }),
        )
    }

    fn finish_program(&mut self, out: &mut impl Write) -> io::Result<()> {
        if !self.output.is_empty() {
            let text = std::mem::take(&mut self.output);
            self.event(
                out,
                "output",
                json!({ "category": "stdout", "output": text }),
            )?;
        }
        self.cursor = None;
        self.event(out, "terminated", json!({}))?;
        self.event(out, "exited", json!({ "exitCode": 0 }))
    }

    fn find_next_bp(&self, start_idx: usize) -> Option<usize> {
        (start_idx..self.steps.len()).find(|&idx| self.breakpoints.contains(&self.steps[idx].line))
    }
}

fn read_dap_message(input: &mut impl BufRead) -> io::Result<Option<Value>> {
    let mut content_length = None;
    loop {
        let mut line = String::new();
        let n = input.read_line(&mut line)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.trim().eq_ignore_ascii_case("Content-Length") {
                content_length = v.trim().parse::<usize>().ok();
            }
        }
    }
    let len = content_length
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing Content-Length"))?;
    let mut body = vec![0u8; len];
    input.read_exact(&mut body)?;
    let val = serde_json::from_slice(&body).map_err(|e| {
        io::Error::new(io::ErrorKind::InvalidData, format!("invalid DAP JSON: {e}"))
    })?;
    Ok(Some(val))
}

fn main() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = io::BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    let mut state = DapState::new();

    while let Some(msg) = read_dap_message(&mut reader)? {
        let req_seq = msg["seq"].as_i64().unwrap_or(0);
        let cmd = msg["command"].as_str().unwrap_or("").to_owned();
        let args = &msg["arguments"];
        match cmd.as_str() {
            "initialize" => {
                state.reply(
                    &mut writer,
                    req_seq,
                    &cmd,
                    json!({
                        "supportsConfigurationDoneRequest": true,
                        "supportsStepBack": false,
                    }),
                )?;
                state.event(&mut writer, "initialized", json!({}))?;
            }
            "setBreakpoints" => {
                state.breakpoints.clear();
                let mut verified = Vec::new();
                if let Some(arr) = args["breakpoints"].as_array() {
                    for bp in arr {
                        let line = bp["line"].as_u64().unwrap_or(0) as usize;
                        if line > 0 {
                            state.breakpoints.insert(line);
                            verified.push(json!({ "verified": true, "line": line }));
                        }
                    }
                }
                state.reply(
                    &mut writer,
                    req_seq,
                    &cmd,
                    json!({ "breakpoints": verified }),
                )?;
            }
            "launch" => {
                let Some(path) = args["program"].as_str() else {
                    state.reply_err(&mut writer, req_seq, &cmd, "missing arguments.program")?;
                    continue;
                };
                state.stop_on_entry = args["stopOnEntry"].as_bool().unwrap_or(false);
                state.program_path = path.to_owned();
                let src = match std::fs::read_to_string(path) {
                    Ok(s) => s,
                    Err(e) => {
                        state.reply_err(
                            &mut writer,
                            req_seq,
                            &cmd,
                            &format!("cannot read {path}: {e}"),
                        )?;
                        continue;
                    }
                };
                let image = match frontend::parse(&src)
                    .and_then(|p| engine::validate(&p)?.mir()?.compile(false))
                {
                    Ok(img) => img,
                    Err(e) => {
                        state.reply_err(
                            &mut writer,
                            req_seq,
                            &cmd,
                            &format!("{}: {}", e.code, e.detail),
                        )?;
                        continue;
                    }
                };
                let mut steps = Vec::new();
                match image.execute_traced_locals(Default::default(), |f, b, pc, span, locals| {
                    let line = src
                        .get(..span.start)
                        .unwrap_or("")
                        .bytes()
                        .filter(|&x| x == b'\n')
                        .count()
                        + 1;
                    steps.push(TraceStep {
                        fn_id: f,
                        block_id: b,
                        pc,
                        line,
                        locals: locals.to_vec(),
                    });
                }) {
                    Ok((output, _)) => {
                        state.output = output;
                        state.steps = steps;
                        state.launched = true;
                        state.reply(&mut writer, req_seq, &cmd, json!({}))?;
                    }
                    Err(e) => {
                        state.reply_err(
                            &mut writer,
                            req_seq,
                            &cmd,
                            &format!("{}: {}", e.error.code, e.error.detail),
                        )?;
                    }
                }
            }
            "configurationDone" => {
                state.reply(&mut writer, req_seq, &cmd, json!({}))?;
                if state.launched {
                    let start = if let Some(bp_idx) = state.find_next_bp(0) {
                        state.cursor = Some(bp_idx);
                        Some("breakpoint")
                    } else if state.stop_on_entry && !state.steps.is_empty() {
                        state.cursor = Some(0);
                        Some("entry")
                    } else {
                        None
                    };
                    if let Some(reason) = start {
                        state.event(
                            &mut writer,
                            "stopped",
                            json!({ "reason": reason, "threadId": 1, "allThreadsStopped": true }),
                        )?;
                    } else {
                        state.finish_program(&mut writer)?;
                    }
                }
            }
            "threads" => {
                state.reply(
                    &mut writer,
                    req_seq,
                    &cmd,
                    json!({ "threads": [{ "id": 1, "name": "main" }] }),
                )?;
            }
            "stackTrace" => {
                let mut frames = Vec::new();
                if let Some(idx) = state.cursor {
                    if let Some(step) = state.steps.get(idx) {
                        frames.push(json!({
                            "id": 1,
                            "name": format!("fn#{}@b{}:{}", step.fn_id, step.block_id, step.pc),
                            "source": { "path": state.program_path },
                            "line": step.line,
                            "column": 1,
                        }));
                    }
                }
                let total = frames.len();
                state.reply(
                    &mut writer,
                    req_seq,
                    &cmd,
                    json!({ "stackFrames": frames, "totalFrames": total }),
                )?;
            }
            "scopes" => {
                state.reply(
                    &mut writer,
                    req_seq,
                    &cmd,
                    json!({ "scopes": [{ "name": "Locals", "variablesReference": 1, "expensive": false }] }),
                )?;
            }
            "variables" => {
                let mut vars = Vec::new();
                if let Some(idx) = state.cursor {
                    if let Some(step) = state.steps.get(idx) {
                        for (i, val) in step.locals.iter().enumerate() {
                            vars.push(json!({
                                "name": format!("${i}"),
                                "value": val,
                                "variablesReference": 0,
                            }));
                        }
                    }
                }
                state.reply(&mut writer, req_seq, &cmd, json!({ "variables": vars }))?;
            }
            "next" | "stepIn" => {
                state.reply(&mut writer, req_seq, &cmd, json!({}))?;
                if let Some(idx) = state.cursor {
                    let cur_line = state.steps[idx].line;
                    let next_idx = if cmd == "stepIn" {
                        (idx + 1 < state.steps.len()).then_some(idx + 1)
                    } else {
                        ((idx + 1)..state.steps.len()).find(|&k| state.steps[k].line != cur_line)
                    };
                    if let Some(ni) = next_idx {
                        state.cursor = Some(ni);
                        state.event(
                            &mut writer,
                            "stopped",
                            json!({ "reason": "step", "threadId": 1, "allThreadsStopped": true }),
                        )?;
                    } else {
                        state.finish_program(&mut writer)?;
                    }
                }
            }
            "continue" => {
                state.reply(
                    &mut writer,
                    req_seq,
                    &cmd,
                    json!({ "allThreadsContinued": true }),
                )?;
                let next_start = state.cursor.map_or(0, |i| i + 1);
                if let Some(bp_idx) = state.find_next_bp(next_start) {
                    state.cursor = Some(bp_idx);
                    state.event(
                        &mut writer,
                        "stopped",
                        json!({ "reason": "breakpoint", "threadId": 1, "allThreadsStopped": true }),
                    )?;
                } else {
                    state.finish_program(&mut writer)?;
                }
            }
            "disconnect" => {
                state.reply(&mut writer, req_seq, &cmd, json!({}))?;
                break;
            }
            _ => {
                state.reply_err(
                    &mut writer,
                    req_seq,
                    &cmd,
                    &format!("unsupported DAP command: {cmd}"),
                )?;
            }
        }
    }
    Ok(())
}
