"""Linux host CPU comparison. Run after a locked release build of both worktrees."""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/data/phase15.csv"
SEED = 15003
STEPS = 24

Number = float | int


class FieldStats(TypedDict):
    median: Number
    bootstrap_median_ci95: list[Number]
    min: Number
    max: Number
    samples: list[Number]


class Accuracy(TypedDict):
    observed_mse: float
    reference_mse: float
    absolute_error: float
    weights: list[float]


class BenchmarkResult(TypedDict):
    seed: int
    batch: int
    steps: int
    rounds: int
    data: str
    rust: str
    host: str
    python: str
    cpu: str
    affinity: int
    binaries: dict[str, list[str]]
    fields: dict[str, FieldStats]
    accuracy: dict[str, Accuracy]


def invoke(*args: str | Path) -> str:
    return subprocess.check_output(args, cwd=ROOT, text=True, timeout=120).strip()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values: list[Number]) -> FieldStats:
    rng = random.Random(SEED)
    medians = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(2000))
    return {"median": statistics.median(values), "bootstrap_median_ci95": [medians[49], medians[1949]],
            "min": min(values), "max": max(values), "samples": values}


def reference_mse(data: list[tuple[float, float]], weights: list[float]) -> float:
    w0, b0, w1, b1, v0, v1, c = weights
    errors = []
    for x, y in data:
        prediction = v0 * (w0*x+b0)**2 + v1 * (w1*x+b1)**2 + c
        errors.append((prediction-y)**2)
    return math.fsum(errors) / len(errors)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("parent_target", type=Path)
    ap.add_argument("candidate_target", type=Path)
    ap.add_argument("--rounds", type=int, default=9)
    args = ap.parse_args()
    if args.rounds < 3:
        ap.error("at least three measured rounds are required")
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    release = args.candidate_target.resolve() / "release"
    versions = {"parent": args.parent_target.resolve()/"release/mn", "candidate": release/"mn"}
    train = release/"mn-train"
    shape = ROOT / "examples/phase14/energy.mn"
    data: list[tuple[float, float]] = [
        (float(x), float(y))
        for x, y in (line.split(",") for line in DATA.read_text().splitlines())
    ]
    result: BenchmarkResult = {
        "seed": SEED,
        "batch": 4,
        "steps": STEPS,
        "rounds": args.rounds,
        "data": digest(DATA),
        "rust": invoke("rustc", "-Vv"),
        "host": platform.platform(),
        "python": platform.python_version(),
        "cpu": next(
            s.split(":", 1)[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        "affinity": cpu,
        "binaries": {
            k: [invoke(p, "--version"), digest(p)]
            for k, p in {**versions, "trainer": train}.items()
        },
        "fields": {},
        "accuracy": {},
    }
    times: dict[str, list[Number]] = {}
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        harness, rss = tmp/"inproc", tmp/"rss"
        folders = sorted({p.parent for p in release.rglob("*.rlib")})
        deps = [a for d in folders for a in ["-L", f"dependency={d}"]]
        invoke("rustc", "--edition=2021", "-O", ROOT/"benchmarks/phase15_training.rs",
               "--extern", f"mn_core={release}/libmn_core.rlib", *deps, "-o", harness)
        invoke("cc", "-O2", ROOT/"benchmarks/peak_rss.c", "-o", rss)
        jobs = [("load", "csv")]
        for backend in ["interpreter", "vm"]:
            jobs.extend((t, backend) for t in ["step", "train", "rss"])
            jobs.extend((build, backend) for build in versions)
        rng = random.Random(SEED)
        for i in range(args.rounds + 1):
            rng.shuffle(jobs)
            for job, mode in jobs:
                if job == "load":
                    value = float(invoke(harness, "load", DATA))
                elif job == "step":
                    value = statistics.median(map(float, invoke(harness, mode, DATA).splitlines()))
                elif job in versions:
                    start = time.perf_counter_ns()
                    out = invoke(versions[job], "run", shape, "--backend", mode)
                    value = time.perf_counter_ns()-start
                    assert out.splitlines() == ["25.0", "[[6.0, 8.0]]", "20.0", "[[3.0, 4.0]]"]
                else:
                    checkpoint = tmp/"trained.mnt"
                    cmd = [train, "train", DATA, checkpoint, "--steps", str(STEPS), "--seed", str(SEED),
                           "--optimizer", "adam", "--rate", "0.02", "--batch", "4", "--backend", mode]
                    start = time.perf_counter_ns()
                    lines = invoke(*([rss] if job=="rss" else []), *cmd).splitlines()
                    value = int(lines[1]) if job=="rss" else time.perf_counter_ns()-start
                    loss = float(lines[0].split("loss=")[1])
                    weights = list(map(float, invoke(train,"inspect",checkpoint).split("=")[1].split(",")))
                    mse = reference_mse(data, weights)
                    assert math.isclose(mse, loss, rel_tol=1e-12, abs_tol=1e-14), (mse,loss)
                    result["accuracy"][mode] = {
                        "observed_mse": loss,
                        "reference_mse": mse,
                        "absolute_error": abs(mse - loss),
                        "weights": weights,
                    }
                    checkpoint.unlink()
                if i:
                    times.setdefault(job+"/"+mode, []).append(value)
        result["fields"] = {name:stats(values) for name, values in times.items()}
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
