"""Exercise strict GCC PGO/LTO and optional Clang ThinLTO on the actual AOT bridge."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
import time

from phase18_programs import MATRIX

# The AOT driver creates a fresh private directory for every build. Strip that
# directory from gcda names so the matched profile is found by the next build.
WRAPPER = """#!/usr/bin/env python3
import os, sys
args = sys.argv[1:]
mode = os.environ["MN_EXPERIMENT_MODE"]
cc = os.environ["MN_EXPERIMENT_CC"]
if mode in ("generate","use"):
    flags = ["-fprofile-" + mode + "=" + os.environ["MN_EXPERIMENT_PROFILE"]]
    if "-c" in args:
        flags += ["-fprofile-prefix-path=" + os.getcwd(), "-Werror=missing-profile", "-Werror=coverage-mismatch"]
elif mode == "lto":
    flags = ["-flto"]
    if "-c" not in args:
        args = [a for a in args if not a.startswith("-fuse-ld=")]
        flags += ["-fuse-ld=bfd"]
elif mode == "thin":
    flags = ["-flto=thin"]
    if "-c" not in args:
        flags.append("-fuse-ld=lld")
else:
    flags = []
os.execv(cc,[cc,*flags,*args])
"""


def run(*args, **kwargs):
    return subprocess.check_output(args, **kwargs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mn",type=Path)
    ap.add_argument("tools",type=Path)
    ap.add_argument("--thin-cc",type=Path)
    args = ap.parse_args()
    mn = args.mn.resolve(strict=True)
    cc = shutil.which("gcc")
    if not cc:
        raise SystemExit("requires GCC")
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wrapper = root/"experiment-cc"
        wrapper.write_text(WRAPPER)
        wrapper.chmod(0o700)
        src = root/"experiment.mn"
        src.write_text("fn main(){let a="+MATRIX+";print(a@a);}")
        profile = root/"profiles"
        profile.mkdir()
        exe = src.with_suffix(".native")
        expected = run(mn,"run",src,"--backend","vm")
        modes = ["baseline","generate","use","lto"]
        if args.thin_cc:
            modes.append("thin")
        result = {}
        for mode in modes:
            compiler = args.thin_cc.resolve(strict=True) if mode=="thin" else cc
            env = dict(os.environ,MN_NATIVE_CC=str(wrapper),MN_MLIR_TOOLS=str(args.tools.resolve()),
                       MN_EXPERIMENT_MODE=mode,MN_EXPERIMENT_CC=str(compiler),MN_EXPERIMENT_PROFILE=str(profile))
            exe.unlink(missing_ok=True)
            start = time.perf_counter()
            run(mn,"build",src,"--target","cpu",env=env)
            build_ms = 1000*(time.perf_counter()-start)
            times = []
            for i in range(15):
                start = time.perf_counter_ns()
                if run(exe) != expected:
                    raise RuntimeError(mode)
                if i>=2:
                    times.append(time.perf_counter_ns()-start)
            result[mode] = dict(elf_bytes=exe.stat().st_size,sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                                build_ms=build_ms,startup_inclusive_ns=times,median_ns=statistics.median(times))
            if mode in {"use","lto","thin"}:
                other = root/"heldout.mn"
                other.write_text("fn main(){print([[2.0,3.0]]@[[7.0],[11.0]]);}")
                other_exe = other.with_suffix(".native")
                other_exe.unlink(missing_ok=True)
                run(mn,"build",other,"--target","cpu",env=env)
                if run(other_exe) != run(mn,"run",other,"--backend","vm"):
                    raise RuntimeError("held-out program mismatch")
                result[mode]["heldout_ok"] = True
            if mode=="generate":
                profiles = list(profile.rglob("*.gcda"))
                if len(profiles)!=1:
                    raise RuntimeError(profiles)
                result[mode]["training_profile_bytes"] = profiles[0].stat().st_size
        # Negative test that GCC did not silently fall back to an unprofiled build.
        empty = root/"empty"
        empty.mkdir()
        exe.unlink()
        env.update(MN_EXPERIMENT_MODE="use",MN_EXPERIMENT_CC=cc,MN_EXPERIMENT_PROFILE=str(empty))
        rejected = subprocess.run([mn,"build",src,"--target","cpu"],env=env,capture_output=True)
        if rejected.returncode!=2 or b"missing-profile" not in rejected.stderr or exe.exists():
            raise RuntimeError(rejected)
        result["missing_profile_rejected"] = True
        print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
