"""Run against an installed CLI with its sibling WebGPU worker."""
import random
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

mn = Path(sys.argv[1]).resolve()
worker = mn.with_name("mn-webgpu-worker")
rng = random.Random(21)
for rows, cols in ((1, 1), (1, 65), (3, 29), (17, 7)):
    bits = [rng.getrandbits(64) for _ in range(rows * cols)]
    bits[:min(3, len(bits))] = [0x8000000000000000, 0x7ff8000000000042, 0x7ff0000000000000][:len(bits)]
    pack = lambda values: struct.pack(f"<{len(values)}Q", *values)
    data = struct.pack("<4s4I", b"MNG1", 7, rows, cols, 0) + pack(bits)
    actual = subprocess.run([worker], input=data, check=True, capture_output=True)
    assert actual.stdout == pack([bits[r*cols+c] for c in range(cols) for r in range(rows)])
for invalid in (b"", data[:-1], data+b"x", struct.pack("<4s4I", b"MNG1", 7, 1000001, 1, 0)):
    failure = subprocess.run([worker], input=invalid, capture_output=True)
    assert failure.returncode and not failure.stdout
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "tensor.mn"
    for decl, output in (("fn","print"),("функц","хэвлэх")):
        path.write_text(f"import std::tensor as t; {decl} main(){{{output}(t::transpose([[1.0,2.0],[3.0,4.0]]));}}")
        def run(backend):
            return subprocess.run([mn,"run",path,"--backend",backend],check=True,capture_output=True).stdout
        assert run("webgpu") == run("vm")
    for backend in ("vm","webgpu"):
        run(backend)
        times = []
        for _ in range(5):
            start = time.perf_counter()
            run(backend)
            times.append((time.perf_counter()-start)*1000)
        print(backend, "median_ms", round(statistics.median(times),3), "samples_ms", [round(x,3) for x in times])
    path.write_text("fn main(){ print([[1.0]] @ [[2.0]]); }")
    failure = subprocess.run([mn,"run",path,"--backend","webgpu"], capture_output=True)
    assert failure.returncode and b"E_WEBGPU" in failure.stderr and not failure.stdout
