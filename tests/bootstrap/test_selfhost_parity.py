"""Phase 8 H04: Rust Stage-0 vs self-hosted Stage-3 semantic parity tests."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
S0 = ROOT / "target/release/mn"
S3 = ROOT / "target/selfhost/stage3_mn"


def _run(cmd: list[str], *, clean_env: bool = False) -> subprocess.CompletedProcess[str]:
    env = {"PATH": "/nonexistent"} if clean_env else dict(os.environ)
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)


@unittest.skipUnless(S0.is_file() and S3.is_file(), "stage0/stage3 binaries not built")
class SelfHostParityTests(unittest.TestCase):
    def _assert_parity(self, src: str, expected_stdout: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            mn_file = d / "prog.mn"
            mn_file.write_text(src, encoding="utf-8")
            native_bin = d / "prog_bin"
            mnbc_file = d / "prog.mnbc"

            # Stage 3 native build under clean-room env -i PATH=/nonexistent (zero Rust/Cargo).
            b = _run([str(S3), "build", str(mn_file), "-o", str(native_bin), "--rebuild"], clean_env=True)
            self.assertEqual(b.returncode, 0, b.stdout + b.stderr)
            nat = _run([str(native_bin)], clean_env=True)
            self.assertEqual(nat.returncode, 0, nat.stdout + nat.stderr)
            self.assertEqual(nat.stdout, expected_stdout)

            # Stage 3 VM.
            s3_vm = _run([str(S3), "run", str(mn_file), "--backend", "vm"], clean_env=True)
            self.assertEqual(s3_vm.returncode, 0, s3_vm.stdout + s3_vm.stderr)
            self.assertEqual(s3_vm.stdout, expected_stdout)

            # Stage 3 MNBC executed by both Stage 3 and Stage 0.
            c = _run([str(S3), "compile", str(mn_file), "-o", str(mnbc_file)], clean_env=True)
            self.assertEqual(c.returncode, 0, c.stdout + c.stderr)
            e3 = _run([str(S3), "exec", str(mnbc_file)], clean_env=True)
            self.assertEqual(e3.returncode, 0, e3.stdout + e3.stderr)
            self.assertEqual(e3.stdout, expected_stdout)
            e0 = _run([str(S0), "exec", str(mnbc_file)])
            self.assertEqual(e0.returncode, 0, e0.stdout + e0.stderr)
            self.assertEqual(e0.stdout, expected_stdout)

            # Stage 0 interpreter.
            r0 = _run([str(S0), "run", str(mn_file)])
            self.assertEqual(r0.returncode, 0, r0.stdout + r0.stderr)
            self.assertEqual(r0.stdout, expected_stdout)

    def test_arithmetic_control_flow_and_recursion_parity(self) -> None:
        src = (
            "fn fact(n: i64) -> i64 {\n"
            "    if n <= 1 { return 1; }\n"
            "    return n * fact(n - 1);\n"
            "}\n"
            "fn main() {\n"
            "    let a = 2 + 3 * 4;\n"
            "    print(a);\n"
            "    print(fact(6));\n"
            "}\n"
        )
        self._assert_parity(src, "14\n720\n")

    def test_bilingual_mn_identifiers_and_utf8_parity(self) -> None:
        src = (
            "функц нэмэх(а: i64, б: i64) -> i64 {\n"
            "    буцаах а + б;\n"
            "}\n"
            "функц main() {\n"
            "    хувьсагч утга = нэмэх(19, 23);\n"
            "    хэвлэх(утга);\n"
            '    хэвлэх("монгол");\n'
            "}\n"
        )
        self._assert_parity(src, "42\nмонгол\n")

    def test_type_and_shape_errors_rejected_by_both_compilers(self) -> None:
        bad_programs = [
            "fn main() { let x: i64 = \"not-an-int\"; print(x); }\n",
            "fn main() { let a = [[1.0, 2.0, 3.0]]; let b = [[1.0], [2.0]]; print(a @ b); }\n",
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, src in enumerate(bad_programs):
                p = Path(td) / f"bad_{idx}.mn"
                p.write_text(src, encoding="utf-8")
                r0 = _run([str(S0), "check", str(p)])
                r3 = _run([str(S3), "build", str(p), "-o", str(Path(td) / f"out_{idx}"), "--rebuild"], clean_env=True)
                self.assertNotEqual(r0.returncode, 0, f"Stage 0 accepted bad_{idx}")
                self.assertNotEqual(r3.returncode, 0, f"Stage 3 accepted bad_{idx}")


if __name__ == "__main__":
    unittest.main()
