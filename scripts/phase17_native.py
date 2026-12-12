"""Compare host ELF executables against MNVM. Requires the Phase 17 build toolchain."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from phase16_mlir import ROOT, program, scalar_and_tensor_cases


ABI_HEADER = ROOT / "crates" / "mn-cli" / "src" / "native" / "native_abi_v1.h"
ABI_C_TEST = ROOT / "tools" / "mlir" / "native_recovery_test.c"
ABI_CPP_TEST = ROOT / "tools" / "mlir" / "native_abi_cpp_test.cpp"


def run(*args, env=None):
    p = subprocess.run(
        args,
        env=env,
        capture_output=True,
        timeout=60,
        check=False,
    )
    return p.returncode, p.stdout, p.stderr


def run_to_full(*args, env=None):
    with open("/dev/full", "wb") as sink:
        p = subprocess.run(
            args,
            env=env,
            stdout=sink,
            stderr=subprocess.PIPE,
            timeout=60,
            check=False,
        )
    return p.returncode, b"", p.stderr


def verify(mn, tools, tmp, all_levels=False):
    env = dict(os.environ, MN_MLIR_TOOLS=str(tools))
    src = tmp / "case.mn"
    exe = src.with_suffix(".native")

    def build(*args, environment=env):
        return run(mn, "build", src, "--target", "cpu", *args, env=environment)

    def compare(text, option, setting, lang):
        src.write_text(text, encoding="utf-8")
        expected = run(mn, "run", src, "--backend", "vm", "--lang", lang)
        assert expected[0] in (0, 1), expected
        result = build(option, setting, "--lang", lang)
        assert result == (0, b"", b""), result
        actual = run(exe)
        assert actual == expected, (text, actual, expected)
        exe.unlink()

    cases = scalar_and_tensor_cases()
    cases.extend([
        program("print([[1.0,2.0,3.0]] @ [[2.0],[3.0],[4.0]]);"),
        program("print([[1.0],[2.0],[3.0]] @ [[4.0,5.0,6.0]]);"),
        program("print([[1.0]] @ [[-0.0]]);"),
    ])
    (tmp / "calc.mn").write_text("pub fn хуваах(x:i64)->i64{\nreturn 3/x;\n}", encoding="utf-8")
    cases.append("импорт calc; функц main(){хэвлэх(calc::хуваах(0));}")
    profiles = [("--profile", value) for value in ("debug", "release")]
    if all_levels:
        profiles = [("--opt-level", str(n)) for n in range(4)]
        matrix = "[[1.0,2.0,3.0,4.0],[5.0,-6.0,7.0,8.0],[9.0,10.0,-11.0,12.0],[13.0,14.0,15.0,16.0]]"
        cases.append(program(f"let a={matrix};print(a@a);"))
    for option, setting in profiles:
        for text in cases:
            compare(text, option, setting, "mn" if "функц" in text else "en")

    if all_levels:
        # Separate multiplication and addition round the last product to 1.0.
        # A fused step preserves the exact residual -2^-54.
        src.write_text(program("print([[-1.0,1.0000000074505806]] @ [[1.0],[0.9999999925494194]]);"))
        for level in range(4):
            assert build("--opt-level", str(level), "--fast-math", "contract-matmul") == (0, b"", b"")
            assert run(exe) == (0, b"[[-5.551115123125783e-17]]\n", b"")
            exe.unlink()
    for text, code in [(program("print([[1.0,2.0]] @ [[1.0]]);"), b"E_SHAPE"),
                       (program("let x=1;if true{print(x);}print(x);"), b"E_MLIR"),
                       (program("print(i64(2.5));"), b"E_MLIR")]:
        src.write_text(text)
        status, out, err = build()
        assert status == 1 and not out and code in err and not exe.exists(), err

    src.write_bytes((ROOT / "examples/matmul.mn").read_bytes())
    assert build(environment=dict(env, MN_MLIR_TOOLS=str(tmp / "missing")))[0] == 2
    invalid_opt = build(environment=dict(env, MN_MLIR_OPT=str(tmp / "missing-opt")))
    assert invalid_opt[0] == 2 and b"19.1.7" in invalid_opt[2] and not exe.exists()
    wrong = tmp / "incompatible-llvm"
    wrong.mkdir()
    (wrong / "mlir-opt").symlink_to("/bin/true")
    wrong_version = build(environment=dict(env, MN_MLIR_TOOLS=str(wrong)))
    assert wrong_version[0] == 2 and b"19.1.7" in wrong_version[2]
    # Fail at final link after the C object was successfully built.
    cc = tmp / "link failure"
    cc.write_text('#!/bin/sh\nfor x do [ "$x" = "-c" ] && exec cc "$@"; done\nexit 23\n')
    cc.chmod(0o700)
    assert build(environment=dict(env, MN_NATIVE_CC=str(cc)))[0] == 2
    assert not exe.exists() and not list(tmp.glob(".mn-native-*"))
    assert build("--profile", "other")[0] == 2 and build("--no-opt")[0] == 2

    assert build() == (0, b"", b"")
    data = exe.read_bytes()
    assert data.startswith(b"\x7fELF") and build()[0] == 2 and exe.read_bytes() == data
    other = tmp / "different path"
    other.mkdir()
    shutil.copy2(src, other / src.name)

    src2 = other / src.name
    assert run(mn, "build", src2, "--target", "cpu", env=env) == (0, b"", b"")
    assert src2.with_suffix(".native").read_bytes() == data, "different ELF bytes"
    lines = subprocess.check_output(["readelf", "--debug-dump=decodedline", exe])
    assert b"case.mn" in lines
    deps = subprocess.check_output(["readelf", "-d", exe])
    assert b"libc.so" in deps and b"LLVM" not in deps and b"MLIR" not in deps
    syms = subprocess.check_output(["nm", "-D", exe])
    assert b" mn_" not in syms
    assert run(mn, "build", src)[0] == 0
    assert run(mn, "exec", src.with_suffix(".mnbc")) == run(exe)
    # Project resolution, dangling destinations and concurrent publication.
    (other / "mn.toml").write_text('[package]\nname="test"\n')
    (other / "rust-toolchain.toml").write_text('[toolchain]\nchannel="invalid-mongolia-test"\n')
    main = other / "main.mn"
    main.write_bytes(src.read_bytes())
    dst = main.with_suffix(".native")
    dst.symlink_to(other / "absent")
    assert run(mn, "build", other, "--target", "cpu", env=env)[0] == 2 and dst.is_symlink()
    dst.unlink()
    jobs = [subprocess.Popen([mn, "build", other, "--target", "cpu"], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
    for job in jobs:
        job.communicate(timeout=60)
    assert sorted(job.returncode for job in jobs) == [0, 2]
    assert run(dst) == run(exe) and not list(other.glob(".mn-native-*"))

    if Path("/dev/full").exists():
        expected_full = run_to_full(mn, "run", src, "--backend", "vm")
        native_full = run_to_full(exe)
        assert expected_full[0] == native_full[0] == 2 and expected_full[1:] == native_full[1:]

    # Independent C and C++ consumers verify the private paired ABI contract.
    cc = os.environ.get("CC", "cc")
    cxx = os.environ.get("CXX", "c++")
    abi_c = tmp / "native_abi_c"
    abi_cpp = tmp / "native_abi_cpp"
    abi_bridge = tmp / "native_abi_bridge.o"
    subprocess.run(
        [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-fno-fast-math",
         "-I", str(ABI_HEADER.parent), "-c", str(ROOT / "crates/mn-cli/src/native/bridge.c"),
         "-o", str(abi_bridge)],
        check=True,
        timeout=60,
    )
    subprocess.run(
        [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-fno-fast-math",
         "-I", str(ABI_HEADER.parent), str(ABI_C_TEST), str(abi_bridge), "-o", str(abi_c)],
        check=True,
        timeout=60,
    )
    subprocess.run(
        [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-fno-fast-math",
         "-I", str(ABI_HEADER.parent), str(ABI_CPP_TEST), str(abi_bridge), "-o", str(abi_cpp)],
        check=True,
        timeout=60,
    )
    assert run(abi_c) == (0, b"", b"")
    assert run(abi_cpp) == (0, b"", b"")

    # Installed standalone application, no compiler, original source or tools in PATH.
    installed = other / "app"
    shutil.copy2(exe, installed)
    src.unlink()
    assert run(installed, env={"PATH": ""}) == (0, b"[[19.0, 22.0], [43.0, 50.0]]\n", b"")
    print(f"{len(cases)} cases x {len(profiles)} profiles matched MNVM status, stdout and stderr; "
          "DWARF, dependency, symbol, installation, failure, cleanup and independent ELF checks passed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mn", type=Path)
    ap.add_argument("tools", type=Path)
    ap.add_argument("--all-levels", action="store_true")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        verify(args.mn.resolve(), args.tools.resolve(), Path(temp), args.all_levels)
