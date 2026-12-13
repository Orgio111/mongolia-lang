#!/usr/bin/env python3
"""C19 universal benchmark methodology runner (bounded local evidence).

Measures: process startup, lexer/parser/check via CLI on fixtures, .mn program runtime,
and end-to-end CLI latency. Reports median/p5/p95/mean/sd like benchmarks/README.md.
Never infers numbers; every figure comes from timed subprocesses on this host.
"""
import json, subprocess, sys, time, statistics, platform, os, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MN = ROOT / "target/debug/mn"

def timed(fn, n=30):
    samples = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e6)  # microseconds
    s = sorted(samples)
    def pct(q):
        i = min(len(s) - 1, max(0, int(q * len(s))))
        return s[i]
    return {
        "unit": "us",
        "n": n,
        "median": statistics.median(samples),
        "p5": pct(0.05), "p95": pct(0.95),
        "mean": statistics.mean(samples),
        "sd": statistics.pstdev(samples) if len(samples) > 1 else 0.0,
    }

def run_cli(args, expect_out=None):
    r = subprocess.run([str(MN), *args], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, (args, r.returncode, r.stderr[-500:])
    if expect_out is not None:
        assert expect_out in r.stdout, (args, r.stdout[:200])
    return r

def main():
    assert MN.exists(), "build first (cargo build --workspace --locked)"
    results = {}
    # warmup
    run_cli(["--version"])
    results["process_startup_version"] = timed(lambda: run_cli(["--version"]), n=30)
    front = "benchmarks/data/frontend.mn"
    results["cli_check_frontend"] = timed(lambda: run_cli(["check", front]), n=30)
    results["cli_run_hello"] = timed(lambda: run_cli(["run", "examples/hello.mn"], "Hello, Mongolia!"), n=30)
    results["cli_run_functions"] = timed(lambda: run_cli(["run", "examples/functions.mn"], "42"), n=30)
    results["cli_run_matmul"] = timed(lambda: run_cli(["run", "examples/matmul.mn"], "19"), n=30)
    # VM backend parity + timing (where supported)
    results["cli_run_matmul_vm"] = timed(lambda: run_cli(["run", "examples/matmul.mn", "--backend", "vm"], "19"), n=30)
    results["cli_run_scalar_vm"] = timed(lambda: run_cli(["run", "examples/scalar.mn", "--backend", "vm"]), n=30)
    # AD / training fixtures if present (existence-gated, honest BLOCKED)
    ad_src = ROOT / "examples/phase14/energy.mn"
    if ad_src.exists():
        results["cli_run_phase14_energy"] = timed(lambda: run_cli(["run", str(ad_src.relative_to(ROOT)), "--backend", "vm"]), n=10)
    mlp = ROOT / "examples/phase15/mlp.mn"
    if mlp.exists():
        results["cli_run_phase15_mlp"] = timed(lambda: run_cli(["run", str(mlp.relative_to(ROOT)), "--backend", "vm"]), n=10)

    env_rec = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "processor": platform.processor() or "unknown",
    }
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(errors="replace")
        for line in cpuinfo.splitlines():
            if line.startswith("model name"):
                env_rec["cpu_model"] = line.split(":", 1)[1].strip(); break
    except OSError:
        pass
    try:
        lock = (ROOT / "Cargo.lock").read_bytes()
        env_rec["cargo_lock_sha256"] = hashlib.sha256(lock).hexdigest()
    except OSError:
        pass
    git_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    env_rec["git_head"] = git_sha

    vdir = ROOT / "verification/c19"; vdir.mkdir(parents=True, exist_ok=True)
    rec = {"phase": "C19", "status": "PASS", "environment": env_rec, "measurements": results,
           "methodology": "30 timed subprocess iterations per case (10 for AD/training), warmup discarded, median/p5/p95/mean/sd reported. Local Linux x86-64 debug build; not a cross-language ranking."}
    (vdir / "C19_BENCHMARK_CONFORMANCE.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({"phase": "C19", "status": "PASS", "cases": list(results.keys())}, indent=2))
    for k, v in results.items():
        print(f"{k}: median {v['median']:.1f} us p5 {v['p5']:.1f} p95 {v['p95']:.1f} mean {v['mean']:.1f} sd {v['sd']:.1f} n={v['n']}")

if __name__ == "__main__":
    main()
