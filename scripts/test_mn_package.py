"""Offline resolver regression suite. Set MN_TEST_COMPILER for bytecode integration."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from mn_package import resolve

DRIVER = Path(__file__).with_name("mn_package.py")


class Packages(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.write("mn.toml", self.manifest("app", 'mathlib={version="1.0.0"}'))
        self.write("src/main.mn", "import mathlib; fn main(){print(mathlib::answer());}")
        self.write("tests/example.mn", "импорт mathlib; функц main(){хэвлэх(mathlib::answer());}")
        self.lib = "registry/mathlib/1.0.0/"
        self.write(self.lib + "mn.toml", self.manifest("mathlib"))
        self.write(self.lib + "src/lib.mn", "pub fn answer()->i64{return 42;}")

    def manifest(self, name, deps=""):
        return f'[package]\nname="{name}"\nversion="1.0.0"\n[dependencies]\n{deps}\n'

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(text, encoding="utf-8")

    def invoke(self, cmd, *args, ok=True):
        proc = subprocess.run(
        [sys.executable, DRIVER, cmd, self.root, *args],
        capture_output=True,
        text=True,
        check=False,
    )
        self.assertEqual(proc.returncode == 0, ok, proc.stderr)
        return proc.stdout

    def test_reproducible_and_tamper(self):
        self.invoke("lock")
        first = (self.root / "mn.lock").read_bytes()
        self.invoke("lock")
        self.assertEqual(first, (self.root / "mn.lock").read_bytes())
        self.invoke("verify")
        self.write(self.lib + "src/lib.mn", "changed")
        self.invoke("verify", ok=False)

    def test_cycle(self):
        self.write(self.lib + "mn.toml", self.manifest("mathlib",'mathlib={version="1.0.0"}'))
        with self.assertRaisesRegex(ValueError, "cyclic"):
            resolve(self.root)

    def test_path_and_identity(self):
        self.write("mn.toml", self.manifest("app",'mathlib={version="1.0.0", path="vendor/mathlib"}'))
        folder = self.root / "vendor"
        folder.mkdir()
        (self.root / self.lib).rename(folder / "mathlib")
        self.invoke("lock")
        self.write("vendor/mathlib/mn.toml", self.manifest("impostor"))
        self.invoke("lock", ok=False)

    def test_traversal(self):
        self.write("mn.toml", self.manifest("app",'mathlib={version="1.0.0", path="../mathlib"}'))
        self.invoke("lock", ok=False)

    def test_module_collision(self):
        self.write("src/mathlib.mn", "")
        self.invoke("lock", ok=False)

    def test_source_order_is_deterministic(self):
        self.write("src/zeta/last.mn", "")
        self.write("src/alpha/first.mn", "")
        _, files = resolve(self.root)
        self.assertEqual(list(files), sorted(files))

    def test_root_src_requires_main(self):
        (self.root / "src/main.mn").unlink()
        with self.assertRaisesRegex(ValueError, "requires src/main.mn"):
            resolve(self.root)

    @unittest.skipUnless(os.name == "posix", "symlink fixture requires POSIX permissions")
    def test_linked_source_directory_is_rejected(self):
        source = self.root / "src"
        source.rename(self.root / "src-real")
        source.symlink_to("src-real", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink in source directory"):
            resolve(self.root)

    @unittest.skipUnless(os.name == "posix", "symlink fixture requires POSIX permissions")
    def test_linked_tests_directory_is_rejected(self):
        tests = self.root / "tests"
        tests.rename(self.root / "tests-real")
        tests.symlink_to("tests-real", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink in tests directory"):
            resolve(self.root)

    @unittest.skipUnless(os.name == "posix", "symlink fixture requires POSIX permissions")
    def test_link(self):
        (self.root / "src/alias.mn").symlink_to(self.root / "mn.toml")
        self.invoke("lock", ok=False)

    @unittest.skipUnless(os.getenv("MN_TEST_COMPILER"), "set MN_TEST_COMPILER to an mn executable")
    def test_vm(self):
        compiler = os.environ["MN_TEST_COMPILER"]
        self.invoke("lock")
        self.invoke("build", "--compiler", compiler)
        artifact = self.root / "main.mnbc"
        subprocess.run([compiler, "verify", artifact], check=True)
        self.assertEqual(subprocess.check_output([compiler, "exec", artifact], text=True), "42\n")
        first = artifact.read_bytes()
        self.invoke("build", "--compiler", compiler)
        self.assertEqual(first, artifact.read_bytes())
        self.assertEqual(self.invoke("test", "--compiler", compiler), "42\n")


if __name__ == "__main__":
    unittest.main()
