"""Measure Phase 13 and Phase 14 on one Linux CPU. Output self-contained observations as JSON."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TIME_KEYS = ("validate_ns", "compile_ns", "interpreter_ns", "vm_ns")
SIZE_KEYS = ("typed_hir_operations", "static_bytecode_instructions", "encoded_bytes")
SEED = 14003


def output(*args):
    proc = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"{args} exited {proc.returncode}\n{proc.stdout}{proc.stderr}")
    return proc.stdout.strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def core_rlib(release):
    canonical = release / "libmn_core.rlib"
    if canonical.is_file():
        return canonical
    candidates = sorted(release.rglob("libmn_core-*.rlib"))
    if len(candidates) != 1:
        names = ", ".join(str(path) for path in candidates) or "none"
        raise RuntimeError(f"expected one Cargo mn_core rlib under {release}, found {names}")
    return candidates[0]


def compile_probe(target, exe):
    release = target / "release"
    artifact = core_rlib(release)
    search = sorted({p.parent for p in release.rglob("*.rlib")})
    paths = [part for directory in search for part in ("-L", f"dependency={directory}")]
    output("rustc", "--edition=2021", "-O", ROOT / "benchmarks/phase14_autodiff.rs",
           "--extern", f"mn_core={artifact}", *paths, "-o", exe)


def fixtures():
    for count in (1, 4, 16):
        lines = []
        var = "x"
        value, derivative = 1.25, 1.0
        for i in range(count):
            lines.append(f"let u{i}={var}*{var}*0.25+0.5;")
            derivative *= 0.5 * value
            value = value * value * 0.25 + 0.5
            var = f"u{i}"
        decl = "fn f(x:f64)->f64{" + "".join(lines) + f"return {var};}}"
        for mode, call, expected in (
            ("primal", "f(1.25)", value),
            ("grad", "grad(f)(1.25)", derivative),
            ("jvp", "jvp(f)(1.25,1.0)", derivative),
        ):
            yield f"scalar{count}/{mode}", decl + f"fn main(){{print({call});}}", expected
    x = "[[1.0,2.0,3.0],[4.0,5.0,6.0]]"
    ones = "[[1.0,1.0,1.0],[1.0,1.0,1.0]]"
    decl = "import std::tensor as t;fn f(x:Tensor<f64,[2,3]>)->f64{return t::sum(x@t::transpose(x));}"
    for mode, call, expected in (
        ("primal", f"f({x})", 155.0),
        ("grad", f"grad(f)({x})", [[10.0, 14.0, 18.0]] * 2),
        ("jvp", f"jvp(f)({x},{ones})", 84.0),
    ):
        yield f"tensor2x3/{mode}", decl + f"fn main(){{print({call});}}", expected


def errors(actual, expected):
    if isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected)
        return [v for a, e in zip(actual, expected) for v in errors(a, e)]
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-13):
        raise ValueError(f"numerical discrepancy: {actual} vs {expected}")
    return [abs(actual - expected)]


def summary(values):
    ordered = sorted(values)
    rng = random.Random(SEED)
    medians = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(2000))
    return dict(median=statistics.median(ordered), mean=statistics.mean(ordered),
                stddev=statistics.stdev(ordered), p05=ordered[len(values) // 20],
                p95=ordered[math.ceil(len(values) * .95) - 1],
                bootstrap_median_95_ci=[medians[49], medians[1949]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent_target", type=Path)
    parser.add_argument("candidate_target", type=Path)
    parser.add_argument("--rounds", type=int, default=30)
    args = parser.parse_args()
    if args.rounds < 2:
        parser.error("need two or more rounds")
    affinity = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {affinity})
    targets = dict(phase13=args.parent_target.resolve(), phase14=args.candidate_target.resolve())
    compilers = {k: t / "release/mn" for k, t in targets.items()}
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "unknown")
    ram = next(s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemTotal"))
    result = dict(cpu=cpu, affinity=affinity, host=platform.platform(), ram=ram,
                  rustc=output("rustc", "-Vv"), rounds=args.rounds, seed=SEED,
                  lock_sha256=digest(ROOT / "Cargo.lock"),
                  executables={k: dict(version=output(exe, "--version"), sha256=digest(exe))
                               for k, exe in compilers.items()}, workloads={})
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rss_probe = tmp / "peak-rss"
        output("cc", "-O2", ROOT / "benchmarks/peak_rss.c", "-o", rss_probe)
        probes = {k: tmp / k for k in targets}
        for k in targets:
            compile_probe(targets[k], probes[k])
        jobs = []
        for name, source, expected in fixtures():
            case = tmp / (name.replace("/", "-") + ".mn")
            case.write_text(source, encoding="utf-8")
            workload = result["workloads"][name] = dict(source=source, expected=expected, builds={})
            for build in targets if name.endswith("/primal") else ["phase14"]:
                exe = compilers[build]
                output(exe, "compile", case)
                image = case.with_suffix(".mnbc")
                result_error = max(errors(ast.literal_eval(output(exe, "exec", image)), expected))
                stats = workload["builds"][build] = dict(max_absolute_error=result_error,
                                                         samples={k: [] for k in TIME_KEYS})
                for stage, path in [("compile", case), ("exec", image)]:
                    # Compile exclusively creates its output. Retain the reference image during RSS runs.
                    keep_image = tmp / "saved.mnbc"
                    if stage == "compile":
                        image.rename(keep_image)
                    samples = []
                    for _ in range(9):
                        samples.append(int(output(rss_probe, exe, stage, path).splitlines()[-1]))
                        if stage == "compile":
                            image.unlink()
                    if stage == "compile":
                        keep_image.rename(image)
                    stats[stage + "_peak_rss_kib"] = samples
                image.unlink()
                jobs.append((build, case, stats))
        rng = random.Random(SEED)
        for _ in range(args.rounds):
            rng.shuffle(jobs)
            for build, case, stats in jobs:
                values = output(probes[build], case).split(",")
                for k, v in zip(TIME_KEYS, values):
                    stats["samples"][k].append(float(v))
                for k, v in zip(SIZE_KEYS, values[len(TIME_KEYS):]):
                    assert stats.setdefault(k, int(v)) == int(v)
        for _, _, stats in jobs:
            stats["summary"] = {k: summary(values) for k, values in stats["samples"].items()}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
