"""Build and time the MNVM in-process probe. Supply a Cargo release target directory."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
target = Path(sys.argv[1]).resolve() / "release"
deps = sorted({p.parent for p in target.rglob("*.rlib")})
if hasattr(os,"sched_setaffinity"):
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
with tempfile.TemporaryDirectory() as tmp:
    probe = Path(tmp)/"probe"
    subprocess.run(["rustc","--edition","2021","-O",root/"benchmarks/recovery_vm.rs",
                    "--extern",f"mn_core={target}/libmn_core.rlib",
                    *(arg for d in deps for arg in ("-L",f"dependency={d}")),"-o",probe],check=True,cwd=root)
    print("case,batch,bytes,raw_dispatch,opt_dispatch,ast_ns,raw_ns,opt_ns,mir_ns,emit_ns,load_ns",flush=True)
    subprocess.run([probe],check=True)
