"""Interleaved Phase 17/18 build and execution timings, including launch."""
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

from phase17_native import measure

ROOT = Path(__file__).resolve().parents[1]
MATRIX = "[[1.0,2.0,3.0,4.0],[5.0,6.0,7.0,8.0],[9.0,10.0,11.0,12.0],[13.0,14.0,15.0,16.0]]"


def programs():
    # Match both branches inside repeated calls. Optimizers may fold known inputs.
    branches = "enum Side<T>{A(T),B(T)} fn inc(n:i64)->i64{return n+1;} fn dec(n:i64)->i64{return n-1;} fn choose(x:Side<i64>)->i64{return match x {A(k)=>inc(k),B(k)=>dec(k)};}"
    calls = "+".join(f"choose(Side::{['A','B'][i%2]}({i}))" for i in range(6))
    return {
        "startup": ("native", "fn main(){}"),
        "scalar": ("native", "fn main(){let a0=1;" + "".join(f"let a{i}=a{i-1}+1;" for i in range(1,41)) + "print(a40);}"),
        "branches": ("native", branches + "fn main(){print("+calls+");}"),
        "matmul": ("native", "fn main(){let a="+MATRIX+";print(a@a);}"),
        "utf8": ("vm", 'import std::string as s;fn main(){print(s::chars("' + "Тензор"*300 + '"));}'),
        "collections": ("vm", "import std::collections as c;fn main(){print(c::sum(c::range(4096)));}"),
        "memory": ("vm", "import std::collections as c;fn main(){" + "".join(f"let x{i}=c::range(4096);" for i in range(20)) +
                   "print("+"+".join(f"c::sum(x{i})" for i in range(20))+");}"),
    }


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase17",type=Path)
    ap.add_argument("phase18",type=Path)
    ap.add_argument("tools",type=Path)
    args = ap.parse_args()
    drivers = {key:path.resolve() for key,path in [("phase17",args.phase17),("phase18",args.phase18)]}
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{cpu})
    env = dict(os.environ, MN_MLIR_TOOLS=str(args.tools.resolve()))
    rng = random.Random(18003)
    results = {}
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for name,(backend,source) in programs().items():
            commands = {}
            expected = None
            samples = {}
            for phase,mn in drivers.items():
                directory = root/name/phase
                directory.mkdir(parents=True)
                src = directory/"program.mn"
                src.write_text(source)
                image = src.with_suffix(".native" if backend=="native" else ".mnbc")
                build = [mn,"build",src] + (["--target","cpu"] if backend=="native" else [])
                execute = [image] if backend=="native" else [mn,"exec",image]
                oracle = subprocess.check_output([mn,"run",src,"--backend","vm"])
                if expected is None:
                    expected = oracle
                if expected != oracle:
                    raise RuntimeError(name)
                commands[phase] = (build,execute,image)
                samples[phase] = {}
            for stage,repeat in [("compile",9),("execute",31)]:
                for i in range(repeat):
                    order = list(drivers)
                    rng.shuffle(order)
                    for phase in order:
                        build,execute,image = commands[phase]
                        if stage=="compile":
                            image.unlink(missing_ok=True)
                        ns,rss = measure(build if stage=="compile" else execute,env)
                        if i>=2:
                            samples[phase].setdefault(stage,[]).append([ns,rss])
                for phase,(_,execute,image) in commands.items():
                    assert subprocess.check_output(execute) == expected
                    samples[phase]["artifact_bytes"] = image.stat().st_size
            results[name] = dict(backend=backend,source_sha256=digest(src),samples=samples)
    print(json.dumps(dict(host=platform.platform(),cpu=cpu,seed=18003,
                          compilers={k:digest(v) for k,v in drivers.items()},results=results),indent=2))


if __name__ == "__main__":
    main()
