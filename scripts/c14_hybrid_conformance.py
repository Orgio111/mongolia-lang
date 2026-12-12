"""Qualify supported hybrid execution paths; this does not implement a JIT."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any


TIMEOUT_SECONDS = 20


def observe(binary: Path, *args: object) -> tuple[int, bytes, bytes]:
    process = subprocess.run(
        [str(binary), *(str(arg) for arg in args)],
        capture_output=True,
        timeout=TIMEOUT_SECONDS,
        check=False,
    )
    return process.returncode, process.stdout, process.stderr


def text(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def error_code(data: bytes) -> bytes | None:
    match = re.search(rb"(E_[A-Z0-9_]+)", data)
    return match.group(1) if match else None


def execution_matches(expected: tuple[int, bytes, bytes], actual: tuple[int, bytes, bytes]) -> bool:
    if expected[:2] != actual[:2]:
        return False
    if expected[0] == 0:
        return expected[2] == actual[2]
    expected_code = error_code(expected[2])
    actual_code = error_code(actual[2])
    return expected_code is not None and expected_code == actual_code


def run_case(binary: Path, root: Path, name: str, source: str, language: str) -> dict:
    source_path = root / f"{name}.mn"
    artifact = source_path.with_suffix(".mnbc")
    source_path.write_text(source, encoding="utf-8")
    if artifact.exists():
        artifact.unlink()

    reference = observe(binary, "run", source_path, "--backend", "interpreter", "--lang", language)
    optimized = observe(binary, "run", source_path, "--backend", "vm", "--lang", language)
    unoptimized = observe(
        binary,
        "run",
        source_path,
        "--backend",
        "vm",
        "--lang",
        language,
        "--no-opt",
    )
    if optimized != reference or unoptimized != reference:
        raise AssertionError(
            {
                "case": name,
                "language": language,
                "reference": reference,
                "optimized": optimized,
                "unoptimized": unoptimized,
            }
        )

    compile_result = observe(binary, "compile", source_path, "--lang", language)
    if compile_result == (0, b"", b""):
        if not artifact.exists():
            raise AssertionError({"case": name, "missing_artifact": True, "compile": compile_result})
        verify_result = observe(binary, "verify", artifact)
        bytecode_result = observe(binary, "exec", artifact, "--lang", language)
        if verify_result != (0, b"", b"") or not execution_matches(reference, bytecode_result):
            raise AssertionError(
                {
                    "case": name,
                    "verify": verify_result,
                    "bytecode": bytecode_result,
                    "reference": reference,
                }
            )
        artifact.unlink()
        return {
            "case": name,
            "language": language,
            "status": "PASS" if reference[0] == 0 else "PASS_RUNTIME_ERROR",
            "reference": {"status": reference[0], "stdout": text(reference[1]), "stderr": text(reference[2])},
            "mnvm_optimized": "MATCH",
            "mnvm_unoptimized": "MATCH",
            "mnbc_verify": "PASS",
            "mnbc_exec": "MATCH_STATUS_OUTPUT_ERROR_CODE",
        }

    if reference[0] == 0 or artifact.exists():
        raise AssertionError(
            {
                "case": name,
                "unexpected_artifact": artifact.exists(),
                "compile": compile_result,
                "reference": reference,
            }
        )
    return {
        "case": name,
        "language": language,
        "status": "PASS_COMPILE_REJECTED",
        "reference": {"status": reference[0], "stdout": text(reference[1]), "stderr": text(reference[2])},
        "mnvm_optimized": "MATCH",
        "mnvm_unoptimized": "MATCH",
        "compile_rejection": "PASS",
    }


def native_case(binary: Path, root: Path, name: str, source: str, tools: Path) -> dict[str, Any]:
    source_path = root / f"{name}.mn"
    executable = source_path.with_suffix(".native")
    source_path.write_text(source, encoding="utf-8")
    expected = observe(binary, "run", source_path, "--backend", "vm")
    build = subprocess.run(
        [str(binary), "build", str(source_path), "--target", "cpu"],
        capture_output=True,
        timeout=60,
        env={**os.environ, "MN_MLIR_TOOLS": str(tools)},
        check=False,
    )
    if build.returncode != 0 or not executable.exists():
        raise AssertionError({"case": name, "build": (build.returncode, build.stdout, build.stderr)})
    actual = subprocess.run([str(executable)], capture_output=True, timeout=20, check=False)
    result: dict[str, Any] = {
        "case": name,
        "status": "PASS" if (actual.returncode, actual.stdout, actual.stderr) == expected else "FAIL",
    }
    result["vm"] = {"status": expected[0], "stdout": text(expected[1]), "stderr": text(expected[2])}
    result["native"] = {"status": actual.returncode, "stdout": text(actual.stdout), "stderr": text(actual.stderr)}
    executable.unlink()
    if result["status"] != "PASS":
        raise AssertionError(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--native-tools", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    if not binary.is_file():
        raise SystemExit(f"not a file: {binary}")

    cases = [
        ("scalar", "fn main(){print(2+3);}"),
        ("control_flow", "fn main(){let x=1;if x==1{print(10);}else{print(20);}}"),
        ("recursion", "fn fact(n:i64)->i64{if n==0{return 1;}return n*fact(n-1);}fn main(){print(fact(5));}"),
        ("tensor", "fn main(){print([[1.0,2.0]] @ [[3.0],[4.0]]);}"),
        ("bilingual", "функц main(){хэвлэх(2+3);}"),
        ("runtime_error", "fn main(){print(1/0);}"),
        ("shape_error", "fn main(){print([[1.0,2.0]] @ [[1.0]]);}"),
    ]
    results = []
    with tempfile.TemporaryDirectory(prefix="mn-c14-") as temporary:
        root = Path(temporary)
        for name, source in cases:
            languages = ("mn",) if name == "bilingual" else ("en", "mn")
            for language in languages:
                results.append(run_case(binary, root, name, source, language))

        native_results = []
        if args.native_tools is not None:
            tools = args.native_tools.resolve(strict=True)
            for name, source in [cases[0], cases[3]]:
                native_results.append(native_case(binary, root, f"native_{name}", source, tools))
            native_status = "PASS"
        else:
            native_status = "NOT_EXECUTED"

    evidence = {
        "phase": "C14",
        "objective": "bounded hybrid execution parity",
        "jit_status": "DEFERRED_BY_DESIGN",
        "binary": str(binary),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "host": subprocess.check_output(["uname", "-srm"], text=True).strip(),
        "hybrid_status": "PASS",
        "case_count": len(results),
        "cases": results,
        "native_aot_status": native_status,
        "native_aot_cases": native_results,
        "claims": [
            "reference interpreter, optimized MNVM, unoptimized MNVM, and MNBC agree for recorded supported fixtures",
            "no executable JIT is present or claimed",
        ],
    }
    if args.evidence is not None:
        args.evidence.parent.mkdir(parents=True, exist_ok=True)
        args.evidence.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"phase": "C14", "hybrid_status": "PASS", "cases": len(results), "native_aot": native_status}))


if __name__ == "__main__":
    main()
