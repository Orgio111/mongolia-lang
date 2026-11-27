"""Compile the Phase 19 strict f64 kernels offline with NVIDIA NVRTC."""
import ctypes as c
import sys
from pathlib import Path

lib = c.CDLL("libnvrtc.so.12")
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


check(lib.nvrtcCreateProgram(c.byref(program), source, b"strict_f64.cu", 0, None, None))
try:
    flags = (c.c_char_p * 2)(b"--gpu-architecture=compute_75", b"--fmad=false")
    status = lib.nvrtcCompileProgram(program, len(flags), flags)
    if status:
        sys.stderr.buffer.write(output(lib.nvrtcGetProgramLogSize, lib.nvrtcGetProgramLog))
        check(status)
    Path(sys.argv[1]).write_bytes(output(lib.nvrtcGetPTXSize, lib.nvrtcGetPTX))
finally:
    check(lib.nvrtcDestroyProgram(c.byref(program)))
