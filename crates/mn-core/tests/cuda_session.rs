#![cfg(unix)]
//! CPU-only MNG2 session tests using a fake worker that speaks the framed
//! protocol. Real CUDA execution stays in the ignored n09 hardware test.
use mn_core::{
    engine::{self, machine::Executable},
    frontend::{project::Sources, Error},
};

use std::{
    env::{remove_var, set_var},
    fs,
    io::Write,
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    sync::Mutex,
    time::Instant,
};

// The fake worker is selected through process-wide env vars; serialize the
// single multi-scenario test body parts that touch current_dir-adjacent env
// so parallel test binaries/runs cannot observe each other's mode mid-run.
static ENV_LOCK: Mutex<()> = Mutex::new(());

fn program(source: &str) -> Executable {
    let mut sources = Sources::default();
    let parsed = sources
        .parse(source.to_owned(), |_| {
            Err("unexpected external module".into())
        })
        .unwrap();
    engine::validate(&parsed)
        .unwrap()
        .mir()
        .unwrap()
        .compile(false)
        .unwrap()
}

fn reference(source: &str) -> String {
    let mut sources = Sources::default();
    let parsed = sources
        .parse(source.to_owned(), |_| {
            Err("unexpected external module".into())
        })
        .unwrap();
    engine::validate(&parsed).unwrap().run().unwrap()
}

const WORKER: &str = r#"#! /usr/bin/env python3
import os, struct, sys, time

def read(count):
    data = b""
    while len(data) < count:
        piece = sys.stdin.buffer.read(count - len(data))
        if not piece:
            return None
        data += piece
    return data

def note(tag):
    with open(os.environ["MN_CUDA_FAKE_LOG"], "ab", buffering=0) as log:
        log.write((tag + "\n").encode())

def fail(message):
    data = message.encode()
    sys.stdout.buffer.write(struct.pack("<I", len(data) + 1))
    sys.stdout.buffer.write(bytes([1]))
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()

def reply(values):
    payload = struct.pack("<%dd" % len(values), *values)
    sys.stdout.buffer.write(struct.pack("<I", len(payload) + 1))
    sys.stdout.buffer.write(bytes([0]))
    sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()

def values(op, m, k, n):
    left = m * k
    right = k * n if op == 5 else 0 if op == 6 else left
    data = struct.unpack("<%dd" % left, read(left * 8))
    other = struct.unpack("<%dd" % right, read(right * 8)) if right else ()
    if op == 1:
        return [x + y for x, y in zip(data, other)]
    if op == 2:
        return [x - y for x, y in zip(data, other)]
    if op == 3:
        return [x * y for x, y in zip(data, other)]
    if op == 4:
        return [x / y for x, y in zip(data, other)]
    if op == 5:
        out = []
        for row in range(m):
            for col in range(n):
                out.append(sum(data[row * k + x] * other[x * n + col] for x in range(k)))
        return out
    return [sum(data)]

mode = os.environ.get("MN_CUDA_FAKE_MODE", "multi")
assert read(4) == b"MNG2"
assert struct.unpack("<I", read(4))[0] == 16
assert read(16) == bytes(16)
note("handshake")
reply([])
if mode == "reject":
    note("rejected")
    fail("synthetic worker failure")
    raise SystemExit(0)
while True:
    header = read(4)
    if header is None:
        note("close")
        raise SystemExit(0)
    length = struct.unpack("<I", header)[0]
    if length == 0:
        note("close")
        reply([])
        raise SystemExit(0)
    op, m, k, n = struct.unpack("<IIII", read(16))
    right = k * n if op == 5 else 0 if op == 6 else m * k
    assert length == 16 + (m * k + right) * 8
    note("op%d %d %d %d" % (op, m, k, n))
    if mode == "block":
        time.sleep(60)
    result = values(op, m, k, n)
    if mode == "truncate":
        sys.stdout.buffer.write(struct.pack("<I", 1))
        sys.stdout.buffer.write(bytes([0]))
        sys.stdout.buffer.flush()
        raise SystemExit(0)
    reply(result)
    if mode == "close_after_first":
        raise SystemExit(0)
"#;

fn process_id() -> u32 {
    std::process::id()
}

fn temporary(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("mn-cuda-{name}-{}", process_id()));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

fn fake_worker(directory: &Path) -> PathBuf {
    let path = directory.join(format!("fake-worker-{}.py", process_id()));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o755)
        .open(&path)
        .unwrap();
    file.write_all(WORKER.as_bytes()).unwrap();
    path
}

#[allow(dead_code)]
fn lock_env() -> std::sync::MutexGuard<'static, ()> {
    ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

fn start(name: &str, mode: &str) -> (PathBuf, PathBuf, PathBuf) {
    let directory = temporary(name);
    let log = directory.join("worker.log");
    let worker = fake_worker(&directory);
    set_var("MN_CUDA_FAKE_LOG", &log);
    set_var("MN_CUDA_FAKE_MODE", mode);
    (directory, log, worker)
}

fn stop(directory: &Path) {
    remove_var("MN_CUDA_FAKE_MODE");
    remove_var("MN_CUDA_FAKE_LOG");
    let _ = fs::remove_dir_all(directory);
}

fn run(source: &str, worker: &Path) -> Result<String, Error> {
    program(source).run_cuda(worker)
}

fn failure(source: &str, worker: &Path) -> Error {
    run(source, worker).expect_err("device failure must not fall back to CPU")
}

const ADD_SUB: &str =
    "fn main(){let a=[[1.0,2.0],[3.0,4.0]];let b=[[5.0,6.0],[7.0,8.0]];print(a+b);print(a-b);}";
const ALL_OPS: &str = "import std::tensor as t;fn main(){let a=[[1.0,2.0],[3.0,4.0]];let b=[[5.0,6.0],[7.0,8.0]];print(a+b);print(a-b);print(a*b);print(a/b);print(a@b);print(t::sum(a));}";
const DYN_ADD: &str =
    "import std::tensor as t;fn main(){let a=[[1.0,2.0],[3.0,4.0]];let d=t::dyn(a);print(d+d);}";
const DYN_SUM: &str =
    "import std::tensor as t;fn main(){let a=[[1.0,2.0],[3.0,4.0]];let d=t::dyn(a);print(t::sum(d));}";
const DYN_TRANSPOSE: &str =
    "import std::tensor as t;fn main(){let a=[[1.0,2.0],[3.0,4.0]];let d=t::dyn(a);print(t::transpose(d));}";

#[test]
fn cuda_session_protocol_contract() {
    let _guard = lock_env();
    // One live worker for a whole run: six framed operations, handshake, close.
    let (directory, log, worker) = start("multi", "multi");
    assert_eq!(run(ALL_OPS, &worker).unwrap(), reference(ALL_OPS));
    let life = fs::read_to_string(&log).unwrap();
    assert_eq!(
        life.lines().filter(|line| line.starts_with("op")).count(),
        6
    );
    assert!(life.lines().any(|line| line == "handshake"));
    assert!(life.lines().any(|line| line == "close"));
    stop(&directory);

    // Worker error status frames as E_CUDA; no CPU fallback.
    let (directory, _, worker) = start("reject", "reject");
    assert_eq!(failure(ADD_SUB, &worker).code, "E_CUDA");
    stop(&directory);

    // A short result frame fails before any result cell is returned.
    let (directory, _, worker) = start("truncate", "truncate");
    let truncated = failure(ADD_SUB, &worker);
    assert_eq!(truncated.code, "E_CUDA");
    assert!(
        truncated.detail.contains("response length"),
        "{}",
        truncated.detail
    );
    stop(&directory);

    // A silent worker is killed and reaped inside the configured deadline.
    let (directory, _, worker) = start("timeout", "block");
    set_var("MN_CUDA_WORKER_TIMEOUT_MS", "250");
    let started = Instant::now();
    let hung = failure(ADD_SUB, &worker);
    assert_eq!(hung.code, "E_CUDA");
    assert!(
        started.elapsed().as_secs() < 5,
        "worker timeout was not bounded"
    );
    remove_var("MN_CUDA_WORKER_TIMEOUT_MS");
    stop(&directory);

    // A worker that exits after the first operation poisons the session.
    let (directory, _, worker) = start("child", "close_after_first");
    assert_eq!(failure(ADD_SUB, &worker).code, "E_CUDA");
    stop(&directory);

    // Rank-2 dynamic tensors NOW dispatch to CUDA for elementwise and Sum.
    // Only Transpose lacks a CUDA kernel and must fail with E_CUDA.
    // DYN_ADD and DYN_SUM should succeed and show worker frames.
    for (name, source) in [("dynadd", DYN_ADD), ("dynsum", DYN_SUM)] {
        let (directory, log, worker) = start(name, "multi");
        let result = run(source, &worker).unwrap();
        assert_eq!(result, reference(source), "{name}");
        let life = fs::read_to_string(&log).unwrap_or_default();
        assert!(
            life.lines().any(|line| line.starts_with("op")),
            "{name} should reach the worker: {life}"
        );
        stop(&directory);
    }

    // DYN_TRANSPOSE has no CUDA kernel (WebGPU only) -> must fail with E_CUDA.
    let (directory, log, worker) = start("dyntranspose", "multi");
    assert_eq!(failure(DYN_TRANSPOSE, &worker).code, "E_CUDA");
    let life = fs::read_to_string(&log).unwrap_or_default();
    assert!(
        !life.lines().any(|line| line.starts_with("op")),
        "dyntranspose must not reach the worker: {life}"
    );
    stop(&directory);
}
