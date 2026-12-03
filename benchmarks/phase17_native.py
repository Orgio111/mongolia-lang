"""Measure Linux AOT vs bytecode on a single pinned CPU, including process launch."""
import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import tempfile
import time
from pathlib import Path


def measure(args, env):
    with open(os.devnull, "wb") as sink:
        start = time.perf_counter_ns()
        p = subprocess.Popen(args, stdout=sink, env=env)
        _, status, usage = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        if p.returncode:
            raise RuntimeError((args, p.returncode))
        return time.perf_counter_ns() - start, usage.ru_maxrss


def sample(args, env, output=None):
    samples = []
    for i in range(40):
        if output:
            output.unlink(missing_ok=True)
        observation = measure(args, env)
        if i >= 10:
            samples.append(observation)
    ns, rss = zip(*samples)
    rng = random.Random(17001)
    boot = sorted(statistics.median(rng.choices(ns, k=len(ns))) / 1e6 for _ in range(2000))
    return dict(median_ci95_ms=[boot[49], boot[1949]], ns=ns, peak_kib=rss, median_ms=statistics.median(ns)/1e6,
                p95_ms=sorted(ns)[28]/1e6, median_peak_kib=statistics.median(rss))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mn", type=Path)
    parser.add_argument("tools", type=Path)
    parser.add_argument("--phase16", type=Path, help="verified Phase 16 CLI to time on this host")
    args = parser.parse_args()
    mn, tools = args.mn.resolve(), args.tools.resolve()
    env = dict(os.environ, MN_MLIR_TOOLS=str(tools))
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    root = Path(__file__).resolve().parents[1]
    programs = {
        "startup": "fn main(){}",
        # A small dependency chain with one observable result, including launch.
        "scalar": "fn main(){let a0=1;" + "".join(
            f"let a{i}=a{i-1}+1;" for i in range(1, 41)) + "print(a40);}",
        "matmul": (root / "examples/matmul.mn").read_text(),
    }
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)/"case.mn"
        nat = src.with_suffix(".native")
        bc = src.with_suffix(".mnbc")
        for name, text in programs.items():
            src.write_text(text)
            r = {"source_sha256": hashlib.sha256(src.read_bytes()).hexdigest()}
            r["compile_native"] = sample([mn,"build",src,"--target","cpu"], env, nat)
            r["compile_vm"] = sample([mn,"build",src], env, bc)
            assert subprocess.check_output([nat]) == subprocess.check_output([mn,"exec",bc])
            r["exec_native"] = sample([nat],env)
            r["exec_vm"] = sample([mn,"exec",bc],env)
            if args.phase16:
                parent = args.phase16.resolve()
                assert subprocess.check_output([parent,"exec",bc]) == subprocess.check_output([nat])
                r["parent_exec_vm"] = sample([parent,"exec",bc],env)
            r["source_vm"] = sample([mn,"run",src,"--backend","vm"],env)
            r["native_bytes"] = nat.stat().st_size
            r["bytecode_bytes"] = bc.stat().st_size
            results[name] = r
    model = next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name"))
    print(json.dumps(dict(host=platform.platform(), cpu=model, affinity=cpu, warmups=10,
                          repetitions=30, parent_sha256=hashlib.sha256(args.phase16.read_bytes()).hexdigest() if args.phase16 else None, compiler_sha256=hashlib.sha256(mn.read_bytes()).hexdigest(),
                          results=results),indent=2))


if __name__ == "__main__":
    main()
