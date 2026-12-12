"""Check the verified MIR/MLIR slice with the LLVM 19.1.7 CPU runner on Linux."""

import argparse
import os
import random
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PASSES = [
    "--convert-scf-to-cf",
    "--convert-vector-to-llvm",
    "--convert-arith-to-llvm",
    "--convert-func-to-llvm",
    "--convert-cf-to-llvm",
    "--reconcile-unrealized-casts",
]


def run(*args, data=None, env=None):
    return subprocess.run(
        args,
        input=data,
        capture_output=True,
        timeout=40,
        env=env,
        check=False,
    )


def ok(*args, **options):
    p = run(*args, **options)
    if p.returncode:
        raise RuntimeError((args, p.returncode, p.stderr.decode(errors="replace")))
    return p.stdout


def program(body):
    return f"fn main(){{{body}}}"


def compare(binary, tools, runtime, source, env):
    vm = run(binary, "run", source, "--backend", "vm")
    observed = ok(binary, "emit-mlir", source, env=env)
    assert observed == ok(binary, "emit-mlir", source, env=env)
    opt = tools / "mlir-opt"
    # Keep locations in the intermediate files. Each pass verifies its result.
    lowered = ok(opt, "--verify-each", "--mlir-print-debuginfo", *PASSES, data=observed)
    assert (
        b"llvm.func @mn_entry" in lowered
        and b"unrealized_conversion_cast" not in lowered
    )
    result = run(
        tools / "mlir-cpu-runner",
        "-e",
        "mn_entry",
        "-entry-point-result=void",
        f"-shared-libs={runtime}",
        data=lowered,
    )
    assert (vm.returncode, vm.stdout) == (result.returncode, result.stdout), (
        source,
        result.stderr,
        vm.stderr,
    )
    if vm.returncode:
        error = re.search(rb"Error\[(\w+)\]", vm.stderr)
        if error is None:
            raise AssertionError(vm.stderr)
        code = error[1]
        trap = re.fullmatch(rb"(\w+) @(\d+)\.\.(\d+)\n", result.stderr)
        assert trap and trap[1] == code
        start, end = map(int, trap.groups()[1:])
        raw = source.read_bytes()
        assert start < end <= len(raw)
        prefix = raw[:start].decode()
        line, col = prefix.count("\n") + 1, len(prefix.split("\n")[-1]) + 1
        assert f"] {line}:{col}:".encode() in vm.stderr, (result.stderr, vm.stderr)
    return observed


def scalar_and_tensor_cases():
    cases = [
        program(
            "print(true);print(false);print(-0.0);print(0.0/0.0);print(1.0/0.0);"
        ),
        program("print(99);print(9223372036854775807+1);"),
        program("print(-(-9223372036854775807-1));"),
        program("print((-9223372036854775807-1)/(-1));"),
        program("print(3037000500*3037000500);"),
        program("print((-9223372036854775807-1)-1);"),
        program("print(-13/5);print(0-7);"),
        "функц main(){хэвлэх(1); хувьсагч үр=0; хэвлэх(1/үр);}",
        # Exact binary64 cancellation; contraction or reassociation can change the result.
        program(
            "print([[-1.0,1.0000000074505806]] @ [[1.0],[0.9999999925494194]]);"
        ),
        "fn identity(x:Tensor<f64,[2,1]>)->Tensor<f64,[2,1]>{return x;}fn main(){print(identity([[2.5],[-4.0]]));}",
        (ROOT / "examples/matmul.mn").read_text(),
        (ROOT / "examples/matmul_mn.mn").read_text(),
        (ROOT / "examples/phase13/nominal.mn").read_text(),
        (ROOT / "examples/phase13/nominal.mn")
        .read_text()
        .replace("Choice::Two(r.value)", "Choice::One(r.value)"),
    ]
    # The nominal fixture's trap is in the root source, as are scalar traps.
    rng = random.Random(16003)
    for _ in range(8):
        a, b, c = [rng.randrange(-10000, 10000) for _ in range(3)]
        cases.append(
            f"fn f(x:i64,y:i64)->i64{{return x*y+({c});}}"
            + program(f"print(f({a},{b}));")
        )
    return cases


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mn", type=Path)
    ap.add_argument("tool_directory", type=Path)
    args = ap.parse_args()
    binary, tools = args.mn.resolve(), args.tool_directory.resolve()
    opt = tools / "mlir-opt"
    env = dict(os.environ, MN_MLIR_OPT=str(opt))
    assert b"19.1.7" in ok(tools / "mlir-cpu-runner", "--version")
    golden = ROOT / "verification/phase16/mixed_syntax.mlir"
    assert (
        ok(binary, "emit-mlir", ROOT / "examples/mixed_syntax.mn", env=env)
        == golden.read_bytes()
    )
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        source = tmp / "case.mn"
        runtime = tmp / "libmn_runner.so"
        ok(
            "rustc",
            "--edition=2021",
            "--crate-type=cdylib",
            "-O",
            ROOT / "tools/mlir/runner.rs",
            "-o",
            runtime,
        )
        cases = scalar_and_tensor_cases()
        for case in cases:
            source.write_text(case, encoding="utf-8")
            compare(binary, tools, runtime, source, env)
        source.write_text("import calc; fn main(){print(calc::square(3.0));}")
        (tmp / "calc.mn").write_text("pub fn square(x:f64)->f64{\nreturn x*x;\n}")
        ir = compare(binary, tools, runtime, source, env)
        assert b'loc("calc.mn":2:' in ir
        (tmp / "calc.mn").write_text(
            'pub fn square(x:f64)->f64{print("hidden");return x*x;}'
        )
        rejected = run(binary, "emit-mlir", source, "--lang", "mn", env=env)
        assert (
            rejected.returncode == 1
            and not rejected.stdout
            and b"calc.mn" in rejected.stderr
            and b"E_MLIR" in rejected.stderr
        )
        negatives = [
            (program("print([[1.0,2.0]] @ [[1.0]]);"), "E_SHAPE"),
            (program("let x=1;if true{print(x);}print(x);"), "E_MLIR"),
            (program("let r=main();"), "E_MLIR"),
            (program("print(i64(2.5));"), "E_MLIR"),
            (program("print([[" + ",".join(["1.0"] * 17) + "]]);"), "E_MLIR"),
            (program("print(1);" * 160), "E_MLIR"),
        ]
        for case, code in negatives:
            source.write_text(case)
            p = run(binary, "emit-mlir", source, env=env)
            assert (p.returncode, p.stdout) == (1, b"") and code.encode() in p.stderr, (
                case,
                p.stderr,
            )
        source.write_text(program("print(42);"))
        for tool in [str(tmp / "absent"), "/bin/true"]:
            p = run(binary, "emit-mlir", source, env=dict(env, MN_MLIR_OPT=tool))
            assert (p.returncode, p.stdout) == (2, b"") and b"19.1.7" in p.stderr
        rejecting = tmp / "rejecting-opt"
        rejecting.write_text(
            '#!/bin/sh\nif [ "$1" = "--version" ]; then echo "LLVM version 19.1.7"; else cat >/dev/null; exit 1; fi\n'
        )
        rejecting.chmod(0o700)
        failed = run(
            binary, "emit-mlir", source, env=dict(env, MN_MLIR_OPT=str(rejecting))
        )
        assert (failed.returncode, failed.stdout) == (
            1,
            b"",
        ) and b"verification failed" in failed.stderr
        malformed = ir.replace(b"arith.mulf", b"arith.invalid_phase16")
        assert (
            malformed != ir
            and run(opt, "--verify-each", data=malformed).returncode != 0
        )
        print(
            f"{len(cases) + 1} deterministic modules verified, converted and executed against MNVM; negative, tool and location checks passed."
        )


if __name__ == "__main__":
    main()
