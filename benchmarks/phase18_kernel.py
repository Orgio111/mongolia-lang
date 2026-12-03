"""Matched, pinned-core timing of the Phase 17 and 18 ABI kernels and optional BLAS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("crates/mn-cli/src/native/bridge.c")
PARENT = "81ae3333374b83a114a634621b7cdf10c94660e3"
FLAGS = ["-O2", "-std=c11", "-ffp-contract=off", "-fno-fast-math"]


def output(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blas", type=Path, help="LP64 library exporting cblas_dgemm")
    parser.add_argument("--isa-trials", action="store_true", help="also measure supported x86 tuning candidates")
    parser.add_argument("--seed", type=int, default=18001)
    args = parser.parse_args()
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    rng = random.Random(args.seed)
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        previous = dest/"phase17.c"
        previous.write_text(output("git","-C",ROOT,"show",f"{PARENT}:{SOURCE}") + "\n")
        binaries = {}
        validation = {}
        for name, bridge in [("phase17",previous), ("phase18",ROOT/SOURCE)]:
            exe = dest/name
            output("cc",*FLAGS,bridge,ROOT/"benchmarks/phase18_kernel.c","-o",exe)
            validation[name] = output(exe,"verify")
            binaries[name] = exe
        cpuinfo = Path("/proc/cpuinfo").read_text().split("\n\n")
        processor = next(dict(line.split(":",1) for line in block.splitlines() if ":" in line)
                         for block in cpuinfo if block.startswith(f"processor\t: {cpu}\n"))
        cpu_flags = next(v.split() for k,v in processor.items() if k.strip()=="flags")
        if args.isa_trials:
            exe = dest/"baseline_only"
            output("cc",*FLAGS,"-DMN_BASELINE_ONLY",ROOT/SOURCE,ROOT/"benchmarks/phase18_kernel.c","-o",exe)
            validation["baseline_only"] = output(exe,"verify")
            binaries["baseline_only"] = exe
            for feature in ("avx2","avx512f"):
                if feature not in cpu_flags:
                    continue
                exe = dest/feature
                output("cc",*FLAGS,f"-m{feature}",ROOT/SOURCE,ROOT/"benchmarks/phase18_kernel.c","-o",exe)
                validation[feature] = output(exe,"verify")
                binaries[feature] = exe
        if args.blas:
            exe = dest/"blas"
            blas = args.blas.resolve(strict=True)
            output("cc",*FLAGS,"-DMN_BENCH_BLAS",ROOT/SOURCE,ROOT/"benchmarks/phase18_kernel.c",
                   blas,f"-Wl,-rpath,{blas.parent}","-o",exe)
            binaries["blas"] = exe
        results = {}
        for n in (1,2,3,4):
            samples = {name: [] for name in binaries}
            checksum = None
            for rep in range(17):
                order = list(binaries)
                rng.shuffle(order)
                for name in order:
                    elapsed, value = output(binaries[name],str(n),"1500000").split()
                    if checksum is None:
                        checksum = value
                    if checksum != value:
                        raise RuntimeError((name,n,checksum,value))
                    if rep >= 2:
                        samples[name].append(float(elapsed)*1e9/1500000)
            ratios = [a/b for a,b in zip(samples["phase17"],samples["phase18"])]
            boot = sorted(statistics.median(rng.choices(ratios,k=len(ratios))) for _ in range(4000))
            results[n] = dict(ns_per_call=samples, median_ns={k:statistics.median(v) for k,v in samples.items()},
                              paired_speedup_ci95=[boot[99],boot[3899]], checksum=checksum)
        streaming = {"phase17": [], "phase18": []}
        for _ in range(9):
            order = list(streaming)
            rng.shuffle(order)
            for name in order:
                elapsed, value = output(binaries[name],"stream").split()
                # Each ordinary output matrix sums to 544; every fifth block adds 28.
                blocks = (64 << 20) // (8*16)
                if int(value) != 544*blocks + 28*((blocks+4)//5):
                    raise RuntimeError((name,value))
                streaming[name].append(float(elapsed))
        model = next(l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name"))
        print(json.dumps(dict(parent=PARENT,host=platform.platform(),model=model,cpu=cpu,cc=output("cc","-dumpfullversion"),
                              flags=FLAGS,isa_flags=cpu_flags,seed=args.seed,blas_sha256=hashlib.sha256(blas.read_bytes()).hexdigest() if args.blas else None,
                              stream_192mib_seconds=streaming,warmups=2,samples=15,calls=1500000,validation=validation,results=results),indent=2))


if __name__ == "__main__":
    main()
