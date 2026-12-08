"""Warm-cache phase comparison and MLIR stage measurements on one Linux CPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import tempfile
import time

from phase16_mlir import PASSES, ROOT, ok


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(samples):
    rng = random.Random(16003)
    stats = sorted(
        statistics.median(rng.choices(samples, k=len(samples))) for _ in range(2000)
    )
    return dict(
        median=statistics.median(samples),
        median_ci95=[stats[49], stats[1949]],
        samples=samples,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ["baseline", "feature_binary", "tool_directory"]:
        ap.add_argument(key, type=Path)
    args = ap.parse_args()
    parent, mn, tools = [
        p.resolve() for p in (args.baseline, args.feature_binary, args.tool_directory)
    ]
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    opt = tools / "mlir-opt"
    env = dict(os.environ, MN_MLIR_OPT=str(opt))
    result = dict(
        host=platform.platform(),
        cpu=next(
            l.split(":", 1)[1].strip()
            for l in Path("/proc/cpuinfo").read_text().splitlines()
            if l.startswith("model name")
        ),
        affinity=cpu,
        rust=ok("rustc", "-Vv").decode().strip(),
        mlir=ok(opt, "--version").decode().strip(),
        binaries={
            str(p.name) + ":" + k: sha(p)
            for k, p in [("parent", parent), ("candidate", mn), ("opt", opt)]
        },
        cases={},
    )
    rng = random.Random(16003)
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        rss = tmp / "rss"
        ok("cc", "-O2", ROOT / "benchmarks/peak_rss.c", "-o", rss)
        for file in ["matmul.mn", "phase13/nominal.mn", "mixed_syntax.mn"]:
            source = ROOT / "examples" / file
            raw = ok(mn, "emit-mlir", source, env=env)
            mid = tmp / "module.mlir"
            mid.write_bytes(raw)
            jobs = {
                "parent_check": [parent, "check", source],
                "candidate_check": [mn, "check", source],
                "emit_verified": [mn, "emit-mlir", source],
                "verify_ir": [opt, mid, "--verify-each"],
                "lower_ir": [opt, mid, "--verify-each", *PASSES],
            }
            costs = {key: [] for key in jobs}
            memory = {key: [] for key in jobs}
            for trial in range(10):
                order = list(jobs)
                rng.shuffle(order)
                for key in order:
                    start = time.perf_counter_ns()
                    output = ok(*jobs[key], env=env)
                    elapsed = time.perf_counter_ns() - start
                    if trial:
                        costs[key].append(elapsed)
                        memory[key].append(
                            int(ok(rss, *jobs[key], env=env).splitlines()[-1])
                        )
                    if key == "lower_ir":
                        llvm_size = len(output)
            result["cases"][file] = dict(
                source_sha256=sha(source),
                ir_bytes=len(raw),
                llvm_dialect_bytes=llvm_size,
                latency_ns={k: summary(v) for k, v in costs.items()},
                rss_kib={k: summary(v) for k, v in memory.items()},
            )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
