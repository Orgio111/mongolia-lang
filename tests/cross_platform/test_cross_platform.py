"""Cross-platform CI root-cause and compatibility regression tests (G01)."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "check_workflows", ROOT / "scripts" / "security" / "check_workflows.py"
)
assert spec and spec.loader
cw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cw)


class TestCrossPlatformCI(unittest.TestCase):
    def test_ci_matrix_covers_ubuntu_windows_macos_ephemeral(self) -> None:
        ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        doc = cw._parse_yaml_subset(ci_text)
        inc = doc["jobs"]["test"]["strategy"]["matrix"]["include"]
        oses = [entry["os"] for entry in inc]
        self.assertIn("ubuntu-latest", oses)
        self.assertIn("windows-latest", oses)
        self.assertIn("macos-latest", oses)
        for os_val in oses:
            self.assertNotIn("self-hosted", str(os_val).lower())

    def test_windows_exe_suffix_handled_in_ci(self) -> None:
        ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("target/release/mn.exe", ci_text)
        self.assertIn("target/release/mn-train.exe", ci_text)
        self.assertIn("runner.os == 'Windows'", ci_text)
        self.assertIn("runner.os != 'Windows'", ci_text)

    def test_crlf_and_lf_examples_and_gitattributes(self) -> None:
        gitattrs = (ROOT / ".gitattributes").read_text(encoding="utf-8")
        self.assertIn("-text", gitattrs)
        # Ensure workflows use LF only (no CRLF corruption breaking bash steps).
        for wf in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
            raw = wf.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF found in {wf.name}")

    def test_distribution_matrix_covers_all_release_targets(self) -> None:
        dist_text = (ROOT / ".github" / "workflows" / "distribution.yml").read_text(
            encoding="utf-8"
        )
        for target in (
            "x86_64-unknown-linux-musl",
            "aarch64-unknown-linux-musl",
            "x86_64-pc-windows-msvc",
            "x86_64-apple-darwin",
            "aarch64-apple-darwin",
        ):
            self.assertIn(target, dist_text)

    def test_verify_script_uses_clean_cargo_env(self) -> None:
        verify_text = (ROOT / "scripts" / "verify.py").read_text(encoding="utf-8")
        self.assertIn("RUSTC_WRAPPER", verify_text)
        self.assertIn("RUSTFLAGS", verify_text)
        self.assertIn("mn.exe", verify_text)

    def test_windows_and_unix_path_normalization(self) -> None:
        from pathlib import PurePosixPath, PureWindowsPath

        win_path = PureWindowsPath(r"crates\mn-core\src\lib.rs")
        posix_equiv = PurePosixPath(*win_path.parts)
        self.assertEqual(str(posix_equiv), "crates/mn-core/src/lib.rs")


if __name__ == "__main__":
    unittest.main()
