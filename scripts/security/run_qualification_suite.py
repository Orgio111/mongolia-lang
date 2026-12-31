"""Unified 20-domain qualification test runner (G03 / VXNQR-MN-034).

Runs every domain available on the current host and honestly marks unavailable
gates (such as bootstrap prior to building stage3_mn) as NOT_EXECUTED.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def _cargo_test(pkg: str, *extra: str) -> list[str]:
    return ["cargo", "test", "-p", pkg, "--locked", *extra]


def build_domains(include_bootstrap: bool) -> list[tuple[str, list[str] | None]]:
    gcc_cmd = [
        "bash",
        "-lc",
        (
            "TMPBIN=$(mktemp /tmp/mn-rt-asan-XXXXXX) && "
            "trap 'rm -f \"$TMPBIN\"' EXIT && "
            "gcc -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined "
            "bootstrap/runtime/mn_runtime.c tests/native/test_mn_runtime_safety.c -o \"$TMPBIN\" && "
            "\"$TMPBIN\""
        ),
    ]
    bootstrap_cmd: list[str] | None = None
    if include_bootstrap and (ROOT / "target/selfhost/stage3_mn").is_file():
        bootstrap_cmd = ["python3", "-m", "unittest", "discover", "-s", "tests/bootstrap", "-v"]
    return [
        ("compiler", _cargo_test("mn-core", "--test", "checked_program")),
        ("lexer", _cargo_test("mn-core", "--test", "unicode_and_parser_security")),
        ("parser", _cargo_test("mn-core", "--test", "unicode_and_parser_security", "--", "bounded_lexer_and_parser_stress")),
        ("unicode", _cargo_test("mn-core", "--test", "unicode_and_parser_security", "--", "unicode_8_file_adversarial_corpus")),
        ("typecheck", _cargo_test("mn-verify", "--test", "contracts")),
        ("shape", _cargo_test("mn-core", "--test", "unicode_and_parser_security", "--", "type_shape_and_all_five_verifiers_enforced")),
        ("ir", _cargo_test("mn-core", "--test", "unicode_and_parser_security", "--", "type_shape_and_all_five_verifiers_enforced")),
        ("bytecode", _cargo_test("mn-core", "--test", "security_phase3")),
        ("runtime", _cargo_test("mn-core", "--test", "conformance_parity")),
        ("ffi", ["cargo", "test", "--manifest-path", "rust_core/Cargo.toml", "--locked"]),
        ("native", gcc_cmd),
        ("cpu", _cargo_test("mn-core", "--test", "cpu_simd_safety")),
        ("cuda", _cargo_test("mn-core", "--test", "gpu_lifecycle_safety")),
        ("webgpu", _cargo_test("mn-core", "--test", "webgpu_safety")),
        ("ai_security", ["python3", "-m", "unittest", "discover", "-s", "tests/ai_security", "-v"]),
        ("checkpoint", ["python3", "-m", "unittest", "discover", "-s", "tests/checkpoint", "-v"]),
        ("supply_chain", ["python3", "-m", "unittest", "discover", "-s", "tests/supply_chain", "-v"]),
        ("ci_security", ["python3", "-m", "unittest", "discover", "-s", "tests/ci_security", "-v"]),
        ("cross_platform", ["python3", "-m", "unittest", "discover", "-s", "tests/cross_platform", "-v"]),
        ("bootstrap", bootstrap_cmd),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-bootstrap", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    env = dict(os.environ, CARGO_BUILD_JOBS="3")
    results: list[dict[str, Any]] = []
    failed = 0
    for domain, cmd in build_domains(args.include_bootstrap):
        if cmd is None:
            results.append({"domain": domain, "status": "NOT_EXECUTED", "exit_code": None, "duration_s": 0.0})
            print(f"[{domain:15s}] NOT_EXECUTED (run with --include-bootstrap after building stage3_mn)")
            continue
        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
            dur = round(time.monotonic() - t0, 2)
            status = "PASS" if proc.returncode == 0 else "FAIL"
            if proc.returncode != 0:
                failed += 1
            results.append({"domain": domain, "status": status, "exit_code": proc.returncode, "duration_s": dur})
            print(f"[{domain:15s}] {status} (exit={proc.returncode}, {dur:.2f}s)")
            if proc.returncode != 0:
                tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-15:])
                print(tail, file=sys.stderr)
        except subprocess.TimeoutExpired:
            failed += 1
            results.append({"domain": domain, "status": "TIMEOUT", "exit_code": -1, "duration_s": 180.0})
            print(f"[{domain:15s}] TIMEOUT")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({"domains": results, "failed": failed}, indent=2) + "\n", encoding="utf-8")

    passed = sum(1 for r in results if r["status"] == "PASS")
    skipped = sum(1 for r in results if r["status"] == "NOT_EXECUTED")
    print(f"Summary: {passed} PASS, {failed} FAIL, {skipped} NOT_EXECUTED / {len(results)} domains")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
