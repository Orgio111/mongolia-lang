"""Compile the Phase 19 strict f64 kernels offline with NVIDIA NVRTC."""
import ctypes as c
import ctypes.util
import os
import sys
from pathlib import Path

library = os.environ.get("NVRTC_LIBRARY") or ctypes.util.find_library("nvrtc")
if not library:
    raise SystemExit("NVRTC_LIBRARY is unset and libnvrtc could not be located")
lib = c.CDLL(library)
source = Path(__file__).with_name("strict_f64.cu").read_bytes()
program = c.c_void_p()


def check(status):
    if status:
        raise RuntimeError(f"NVRTC status {status}")


def output(size_fn, data_fn):
    size = c.c_size_t()
    check(size_fn(program, c.byref(size)))
    buf = c.create_string_buffer(size.value)
    check(data_fn(program, buf))
    return buf.value


if len(sys.argv) != 2:
    raise SystemExit(f"usage: {Path(sys.argv[0]).name} OUTPUT.ptx")
# sm_89 (Ada Lovelace, e.g. RTX 4050 Laptop) is the only arch supporting
# the BF16 WMMA fragments used in strict_f64.cu; sm_75 rejects them.
architecture = os.environ.get("CUDA_ARCH", "compute_89")
if not architecture.startswith(("compute_", "sm_")):
    raise SystemExit("CUDA_ARCH must start with compute_ or sm_")
check(lib.nvrtcCreateProgram(c.byref(program), source, b"strict_f64.cu", 0, None, None))
try:
    cuda_include = os.environ.get("CUDA_INCLUDE", "/opt/cuda/include")
    flags = (c.c_char_p * 3)(
        f"--gpu-architecture={architecture}".encode(),
        b"--fmad=false",
        f"-I{cuda_include}".encode(),
    )
    status = lib.nvrtcCompileProgram(program, len(flags), flags)
    if status:
        sys.stderr.buffer.write(output(lib.nvrtcGetProgramLogSize, lib.nvrtcGetProgramLog))
        check(status)
    Path(sys.argv[1]).write_bytes(output(lib.nvrtcGetPTXSize, lib.nvrtcGetPTX))
finally:
    check(lib.nvrtcDestroyProgram(c.byref(program)))
