"""Profile native build stages and trial private reuse of a strict bridge object."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

# Each run owns a private directory, one immutable host toolchain and one ABI.
# Reuse only the bridge compiled from identical bytes and an identical argv.
WRAPPER = """#!/usr/bin/env python3
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
name = Path(sys.argv[0]).name
args = sys.argv[1:]
tool = json.loads(os.environ["MN_PROFILE_TOOLS"])[name]
start = time.monotonic_ns()
cached = False
if name == "cc" and "-c" in args and os.environ["MN_PROFILE_REUSE"] == "yes":
    key = hashlib.sha256(Path("bridge.c").read_bytes() + json.dumps([tool,args]).encode()).hexdigest()
    obj = Path(os.environ["MN_PROFILE_ROOT"])/key
    cached = obj.exists()
    if cached:
        shutil.copyfile(obj,"bridge.o")
        status = 0
    else:
        status = subprocess.call([tool,*args])
        if status==0:
            shutil.copyfile("bridge.o",obj)
else:
    status = subprocess.call([tool,*args])
with open(os.environ["MN_PROFILE_LOG"], "a") as f:
    print(json.dumps([name,args[0],time.monotonic_ns()-start,cached,status]),file=f)
sys.exit(status)
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mn",type=Path)
    ap.add_argument("tools",type=Path)
    args = ap.parse_args()
    mn = args.mn.resolve(strict=True)
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src = root/"profile.mn"
        src.write_text("fn main(){print([[2.0,3.0]]@[[4.0],[5.0]]);}")
        exe = src.with_suffix(".native")
        names = ["opt","mlir-opt","mlir-translate","llc"]
        mapping = {n:str((args.tools/n).resolve(strict=True)) for n in names}
        mapping.update(cc=shutil.which("cc"),rustc=shutil.which("rustc"))
        for n in mapping:
            wrapper = root/n
            wrapper.write_text(WRAPPER)
            wrapper.chmod(0o700)
        env = dict(os.environ,MN_PROFILE_TOOLS=json.dumps(mapping),MN_PROFILE_ROOT=td,
                   MN_NATIVE_CC=str(root/"cc"),MN_MLIR_TOOLS=td,PATH=td+os.pathsep+os.environ["PATH"])
        results = []
        reference = None
        for index in range(10):
            reuse = index%2==1
            log = root/f"{index}.jsonl"
            env.update(MN_PROFILE_LOG=str(log),MN_PROFILE_REUSE="yes" if reuse else "no")
            start = time.monotonic_ns()
            subprocess.run([mn,"build",src,"--target","cpu"],env=env,check=True)
            ns = time.monotonic_ns()-start
            elf = exe.read_bytes()
            if reference is None:
                reference = elf
            if elf!=reference or subprocess.check_output([exe])!=b"[[23.0]]\n":
                raise RuntimeError("ELF or result changed")
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            assert any(row[3] for row in calls) == (reuse and index>1)
            results.append(dict(reuse=reuse,total_ns=ns,stages=calls))
            exe.unlink()
        print(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
