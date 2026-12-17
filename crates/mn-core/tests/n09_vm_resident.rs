#![cfg(all(unix, target_endian = "little"))]
use mn_core::{
    engine::{
        self,
        machine::{Executable, Limits},
        resident::Telemetry,
    },
    frontend::project::Sources,
};
use std::path::PathBuf;

fn worker() -> PathBuf {
    std::env::var_os("MN_CUDA_WORKER")
        .expect("set MN_CUDA_WORKER")
        .into()
}
fn compile(src: &str, opt: bool) -> Executable {
    let program = Sources::default()
        .parse(src.to_owned(), |_| Err("unexpected module".into()))
        .unwrap();
    let vm = engine::validate(&program)
        .unwrap()
        .mir()
        .unwrap()
        .compile(opt)
        .unwrap();
    Executable::decode(&vm.encode().unwrap()).unwrap()
}
fn parity(vm: &Executable) -> Telemetry {
    let (cpu, expected) = vm.execute(Limits::default()).unwrap();
    let (gpu, stats, t) = vm.execute_cuda(&worker(), Limits::default()).unwrap();
    assert_eq!(cpu, gpu);
    assert_eq!(stats.tensor_bytes, expected.tensor_bytes);
    assert_eq!(stats.instructions, expected.instructions);
    assert_eq!(stats.peak_frames, expected.peak_frames);
    assert_eq!(stats.peak_values, expected.peak_values);
    let t = t.expect("expected MNG3");
    eprintln!("{gpu:?} {t:?}");
    assert_eq!(t.live_bytes, 0);
    t
}

const CHAIN: &str = "
    import std::tensor as t;
    fn twice(x:Tensor<f64,[2,2]>) -> Tensor<f64,[2,2]> { return x+x; }
    fn main(){
        let a = [[1.0,2.0],[3.0,4.0]];
        let b = [[2.0,0.0],[0.0,2.0]];
        let c = a@b;
        let d = twice(move c);
        print(t::sum(d+a));
    }";

/// PROBE: temporary scaffolding, remove before final report.
const PROBE_WORKER: &str = r#"#!/usr/bin/env python3
import struct, sys

MAXE = 1000000
MAXW = 1000000
BUDGET = 24000000
SLOTS = 64

size = [0] * SLOTS
blob = [None] * SLOTS
sid = [0] * SLOTS
rows = [0] * SLOTS
cols = [0] * SLOTS
log = []

C = {'live': 0, 'reserved': 0, 'peak': 0, 'allocs': 0, 'hits': 0,
     'up': 0, 'down': 0, 'launches': 0, 'work': 0, 'last': 0}


def reply(payload=b''):
    sys.stdout.buffer.write(struct.pack('<IB', len(payload) + 1, 0) + payload)
    sys.stdout.buffer.flush()


def fail(message):
    text = message.encode()
    sys.stdout.buffer.write(struct.pack('<IB', len(text) + 1, 1) + text)
    sys.stdout.buffer.flush()


def read(n):
    out = b''
    while len(out) < n:
        chunk = sys.stdin.buffer.read(n - len(out))
        if not chunk:
            raise EOFError('eof')
        out += chunk
    return out


def area(r, c):
    n = r * c
    if not 1 <= n <= MAXE:
        raise ValueError('invalid tensor extent')
    return n


def f64(i):
    n = len(blob[i]) // 8
    return list(struct.unpack('<%dd' % n, bytes(blob[i])))


def create(r, c, kind=0):
    cell = 8 if kind == 0 else 2
    n = area(r, c)
    need = n * cell
    if C['last'] == 0xffffffff or need > BUDGET - C['live']:
        raise ValueError('resident handle or byte budget exhausted')
    slot = None
    for i in range(SLOTS):
        if sid[i]:
            continue
        slot = i
        if size[i] == need:
            break
    if slot is None:
        raise ValueError('resident slot limit')
    if size[slot] == need:
        C['hits'] += 1
    else:
        for i in range(SLOTS):
            if not sid[i] and (i == slot or need > BUDGET - C['reserved']):
                C['reserved'] -= size[i]
                size[i] = 0
        size[slot] = need
        C['reserved'] += need
        if C['reserved'] > C['peak']:
            C['peak'] = C['reserved']
        C['allocs'] += 1
    C['live'] += need
    C['last'] += 1
    sid[slot] = C['last']
    rows[slot], cols[slot] = r, c
    blob[slot] = bytearray(need)
    return slot


def lookup(i):
    for k in range(SLOTS):
        if i and sid[k] == i:
            return k
    raise ValueError('unknown resident handle')


def recycle(slot):
    C['live'] -= size[slot]
    sid[slot] = 0


def main():
    try:
        magic = read(4)
        if magic != b'MNG3':
            fail('bad magic')
            return 1
        reply()
        while True:
            head = read(4)
            length = struct.unpack('<I', head)[0]
            if not length:
                reply()
                return 0
            body = read(length)
            if len(body) < 16:
                fail('invalid resident frame')
                continue
            op, a, b, pad = struct.unpack('<IIII', body[:16])
            log.append((op, a, b, length))
            extra = {7: 16, 10: 12, 11: 32, 12: 4, 13: 8}.get(op, 0)
            upload = op in (1, 8, 9)
            if pad or (not upload and length != 16 + extra) or (4 <= op <= 6 and b) or (op == 6 and a):
                fail('invalid resident header')
                continue
            if upload:
                kind = 0 if op == 1 else (1 if op == 8 else 2)
                n = area(a, b)
                need = n * (8 if kind == 0 else 2)
                if length != 16 + need:
                    fail('resident upload length mismatch')
                    continue
                slot = create(a, b, kind)
                payload = bytes(body[16:])
                if len(payload) != need:
                    fail('short upload')
                    continue
                blob[slot] = bytearray(payload)
                C['up'] += need
                reply(struct.pack('<I', sid[slot]))
            elif op in (2, 3):
                x, y = lookup(a), lookup(b)
                if op == 2:
                    if (rows[x], cols[x]) != (rows[y], cols[y]):
                        fail('resident shape mismatch')
                        continue
                    r, c = rows[x], cols[y]
                    p, q = f64(x), f64(y)
                    vals = [i + j for i, j in zip(p, q)]
                    cost = len(vals)
                else:
                    if cols[x] != rows[y]:
                        fail('resident shape mismatch')
                        continue
                    r, c = rows[x], cols[y]
                    k = cols[x]
                    p, q = f64(x), f64(y)
                    vals = [sum(p[i * k + t] * q[t * c + j] for t in range(k))
                            for i in range(r) for j in range(c)]
                    cost = r * c * k
                if cost > MAXW - C['work']:
                    fail('CUDA session work limit')
                    continue
                slot = create(r, c)
                blob[slot] = bytearray(struct.pack('<%dd' % len(vals), *vals))
                C['work'] += cost
                C['launches'] += 1
                reply(struct.pack('<I', sid[slot]))
            elif op == 4:
                x = lookup(a)
                C['down'] += size[x]
                reply(bytes(blob[x]))
            elif op == 5:
                recycle(lookup(a))
                reply()
            elif op == 6:
                reply(struct.pack('<9Q', C['live'], C['reserved'], C['peak'],
                                  C['allocs'], C['hits'], C['up'], C['down'],
                                  C['launches'], C['work']))
            elif op == 10:
                outer, width, stride = struct.unpack('<III', body[16:28])
                x = lookup(a)
                count = area(outer, stride)
                cells = area(count, width)
                if cells != area(rows[x], cols[x]) or not b or count % b:
                    fail('invalid resident reduction')
                    continue
                if cells > MAXW - C['work']:
                    fail('CUDA session work limit')
                    continue
                slot = create(b, count // b)
                vals = f64(x)
                out = [sum(vals[g * width:(g + 1) * width]) for g in range(count)]
                blob[slot] = bytearray(struct.pack('<%dd' % len(out), *out))
                C['work'] += cells
                C['launches'] += 1
                reply(struct.pack('<I', sid[slot]))
            else:
                fail('invalid resident operation')
    except Exception as exc:
        sys.stderr.write('%s\n' % exc)
        return 2


main()
"#;

fn probe_worker(tag: &str) -> std::path::PathBuf {
    use std::{fs, os::unix::fs::PermissionsExt};
    let dir = std::env::temp_dir().join(format!("mn-probe-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let worker = dir.join("worker");
    fs::write(&worker, PROBE_WORKER).unwrap();
    fs::set_permissions(&worker, fs::Permissions::from_mode(0o700)).unwrap();
    worker
}

fn parity_probe(vm: &Executable, worker: &std::path::Path) -> Telemetry {
    let (cpu, expected) = vm.execute(Limits::default()).unwrap();
    let (gpu, stats, t) = vm.execute_cuda(worker, Limits::default()).unwrap();
    assert_eq!(cpu, gpu);
    assert_eq!(stats.tensor_bytes, expected.tensor_bytes);
    assert_eq!(stats.instructions, expected.instructions);
    assert_eq!(stats.peak_frames, expected.peak_frames);
    assert_eq!(stats.peak_values, expected.peak_values);
    let t = t.expect("expected MNG3");
    eprintln!("{gpu:?} {t:?}");
    assert_eq!(t.live_bytes, 0, "device slots still resident at close");
    t
}

#[test]
fn probe_chain() {
    let worker = probe_worker("chain");
    for opt in [false, true] {
        let vm = compile(CHAIN, opt);
        let t = parity_probe(&vm, &worker);
        assert_eq!(vm.run_cuda(&worker).unwrap(), "50.0\n");
        assert_eq!(
            (t.h2d_bytes, t.d2h_bytes, t.launches, t.work),
            (64, 8, 4, 20)
        );
    }
    let _ = std::fs::remove_dir_all(worker.parent().unwrap());
}

#[test]
fn probe_slots() {
    let worker = probe_worker("slots");
    let mut source = String::from("fn main(){let a=[[1.0]];");
    for i in 0..72 {
        source.push_str(&format!("let x{i}=a+[[{i}.0]];"));
    }
    source.push_str("print(x0+x71);print(x1+x70);}");
    let vm = compile(&source, true);
    assert_eq!(vm.run().unwrap(), "[[73.0]]\n[[73.0]]\n");
    let t = parity_probe(&vm, &worker);
    assert_eq!(t.launches, 74);
    assert!(t.peak_reserved_bytes <= 64 * 8, "{}", t.peak_reserved_bytes);
    let _ = std::fs::remove_dir_all(worker.parent().unwrap());
}

#[test]
fn probe_loop_exit() {
    let worker = probe_worker("loop");
    let vm = compile(
        "import std::process as p;
        fn main(){
            let a=[[1.0]]; let mut x=a; let mut i=0;
            while i<150 { x=x+a; i=i+1; }
            print(x); p::exit(7); print(2);
        }",
        false,
    );
    let t = parity_probe(&vm, &worker);
    assert_eq!((t.h2d_bytes, t.d2h_bytes, t.launches), (8, 8, 150));
    assert!(t.reuses > 140);
    let _ = std::fs::remove_dir_all(worker.parent().unwrap());
}

#[test]
fn probe_dynamic() {
    let worker = probe_worker("dyn");
    let vm = compile(
        "import std::tensor as t;
        fn main(){
            let a=t::dyn([[9.0,9.0],[1.0,2.0],[3.0,4.0]]);
            let b=t::view(a,1,2);
            let c=b+b;
            let d=c@b;
            print(t::rows(d)); print(t::dim(d,1)); print(t::sum(d)); print(t::get(d,0));
        }",
        true,
    );
    let t = parity_probe(&vm, &worker);
    assert_eq!((t.h2d_bytes, t.d2h_bytes, t.launches), (32, 40, 3));
    let _ = std::fs::remove_dir_all(worker.parent().unwrap());
}
#[test]
fn missing_worker_is_not_a_cpu_fallback() {
    let vm = compile(CHAIN, false);
    assert_eq!(
        vm.run_cuda(std::path::Path::new("")).unwrap_err().code,
        "E_CUDA"
    );
}
#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn decoded_calls_aliases_and_move() {
    for opt in [false, true] {
        let vm = compile(CHAIN, opt);
        let t = parity(&vm);
        assert_eq!(
            (t.h2d_bytes, t.d2h_bytes, t.launches, t.work),
            (64, 8, 4, 20)
        );
        assert_eq!(vm.run_cuda(&worker()).unwrap(), "50.0\n");
    }
}
#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn dynamic_view_and_host_boundary() {
    let vm = compile(
        "import std::tensor as t;
        fn main(){
            let a=t::dyn([[9.0,9.0],[1.0,2.0],[3.0,4.0]]);
            let b=t::view(a,1,2);
            let c=b+b;
            let d=c@b;
            print(t::rows(d)); print(t::dim(d,1)); print(t::sum(d)); print(t::get(d,0));
        }",
        true,
    );
    let t = parity(&vm);
    assert_eq!((t.h2d_bytes, t.d2h_bytes, t.launches), (32, 40, 3));
}
#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn slot_reuse_and_exit() {
    let vm = compile(
        "import std::process as p;
        fn main(){
            let a=[[1.0]]; let mut x=a; let mut i=0;
            while i<150 { x=x+a; i=i+1; }
            print(x); p::exit(7); print(2);
        }",
        false,
    );
    let t = parity(&vm);
    assert_eq!((t.h2d_bytes, t.d2h_bytes, t.launches), (8, 8, 150));
    assert!(t.reuses > 140);
}
#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn mixed_cuda_and_legacy_only() {
    let vm = compile(
        "fn main(){let a=[[3.0]];let b=a+a;let c=b*a;print(c+b);print(b);}",
        false,
    );
    let t = parity(&vm);
    assert_eq!(t.launches, 2);
    let vm = compile("fn main(){let a=[[3.0]];print(a*a-a);}", false);
    let (text, _, telemetry) = vm.execute_cuda(&worker(), Limits::default()).unwrap();
    assert_eq!(text, "[[6.0]]\n");
    assert!(telemetry.is_none());
}
#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn limits_and_shapes() {
    let vm = compile(CHAIN, true);
    let (_, s) = vm.execute(Limits::default()).unwrap();
    for limits in [
        Limits {
            tensor_bytes: s.tensor_bytes - 1,
            ..Limits::default()
        },
        Limits {
            instructions: s.instructions - 1,
            ..Limits::default()
        },
        Limits {
            live_values: 1,
            ..Limits::default()
        },
    ] {
        let cpu = vm.execute(limits).unwrap_err().error;
        let gpu = vm.execute_cuda(&worker(), limits).unwrap_err();
        assert_eq!((gpu.code, gpu.span), (cpu.code, cpu.span));
    }
    // A cheap outer product followed by 101^3 work. The VM must reject
    // the second product before the worker's own cumulative work check.
    let col = vec!["[1.0]"; 101].join(",");
    let row = vec!["1.0"; 101].join(",");
    let vm = compile(
        &format!("fn main(){{let a=[{col}]@[[{row}]];print(a@a);}}"),
        true,
    );
    let cpu = vm.run().unwrap_err();
    let gpu = vm.run_cuda(&worker()).unwrap_err();
    assert_eq!(cpu.code, "E_LIMIT");
    assert_eq!((gpu.code, gpu.span), (cpu.code, cpu.span));
    for expr in ["a+b", "a@b"] {
        let vm = compile(
            &format!(
                "import std::tensor as t;
            fn main(){{
                let a=t::dyn([[1.0,2.0]]); let b=t::dyn([[1.0]]);
                let c={expr}; print(t::sum(c));
            }}"
            ),
            true,
        );
        let cpu = vm.run().unwrap_err();
        let gpu = vm.run_cuda(&worker()).unwrap_err();
        assert_eq!(cpu.code, "E_SHAPE");
        assert_eq!(
            (gpu.code, gpu.span, gpu.detail),
            (cpu.code, cpu.span, cpu.detail)
        );
    }
}

#[test]
#[ignore = "requires MNG3 CUDA worker"]
fn more_live_bindings_than_slots() {
    let mut source = String::from("fn main(){let a=[[1.0]];");
    for i in 0..72 {
        source.push_str(&format!("let x{i}=a+[[{i}.0]];"));
    }
    source.push_str("print(x0+x71);print(x1+x70);}");
    let vm = compile(&source, true);
    assert_eq!(vm.run().unwrap(), "[[73.0]]\n[[73.0]]\n");
    let t = parity(&vm);
    assert_eq!(t.launches, 74);
    assert!(t.peak_reserved_bytes <= 64 * 8);
}

#[test]
fn only_negotiate_before_execution() {
    use std::{fs, os::unix::fs::PermissionsExt};
    let dir = std::env::temp_dir().join(format!("mn-vm-protocol-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let worker = dir.join("worker");
    let log = dir.join("log");
    // A legacy-only worker exits on unknown magic; an MNG3 worker that
    // acknowledges the greeting but fails an upload must never be retried.
    fs::write(
        &worker,
        r#"#!/usr/bin/env python3
import pathlib,struct,sys
root=pathlib.Path(__file__).parent
read=sys.stdin.buffer.read
def reply(data=b''):
    sys.stdout.buffer.write(struct.pack('<IB',len(data)+1,0)+data)
    sys.stdout.buffer.flush()
magic=read(4)
with (root/'log').open('ab') as f: f.write(magic)
if magic==b'MNG3':
    if (root/'ack').exists():
        reply()
        read(4)
    sys.exit(0)
assert magic==b'MNG2'
assert read(20)==struct.pack('<I',16)+bytes(16)
reply()
while True:
    n,=struct.unpack('<I',read(4))
    if not n:
        reply()
        break
    op,m,k,n,x,y=struct.unpack('<IIIIdd',read(n))
    assert (op,m,k,n)==(1,1,1,1)
    reply(struct.pack('<d',x+y))
"#,
    )
    .unwrap();
    fs::set_permissions(&worker, fs::Permissions::from_mode(0o700)).unwrap();
    let vm = compile("fn main(){let a=[[1.0]];print((a+a)+a);}", true);
    let (text, _, stats) = vm.execute_cuda(&worker, Limits::default()).unwrap();
    assert_eq!(text, "[[3.0]]\n");
    assert!(stats.is_none());
    assert_eq!(fs::read(&log).unwrap(), b"MNG3MNG2");
    fs::write(dir.join("ack"), b"").unwrap();
    let e = vm.run_cuda(&worker).unwrap_err();
    assert_eq!(e.code, "E_CUDA");
    assert!(e.span.end > e.span.start);
    assert_eq!(fs::read(&log).unwrap(), b"MNG3MNG2MNG3");
    fs::remove_dir_all(dir).unwrap();
}
