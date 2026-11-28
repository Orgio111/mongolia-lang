"""Collect local development qualification evidence, including missing checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mn", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
binary = args.mn.resolve(strict=True)
env = dict(os.environ, MN_TEST_COMPILER=str(binary))
py = sys.executable
checks = [
    ("binary version", [binary, "--version"]),
    ("workspace version", [py, "scripts/release/version.py"]),
    ("SPDX consistency", [py, "scripts/release/check_sbom.py"]),
    ("inline examples", [py, "scripts/release/verify_docs.py", binary]),
    ("VM differential", [py, "scripts/phase12_diff.py", binary]),
    ("project conformance", [py, "scripts/phase13_project_conformance.py", binary]),
    ("gradients", [py, "scripts/phase14_gradients.py", binary]),
    ("offline packages", [py, "scripts/test_mn_package.py", "-v"]),
    ("reference inference", [py, "experimental/inference/test_decoder.py", "-v"]),
    ("inference timing", [py, "experimental/inference/benchmark.py"]),
]
for options in ("build --workspace --locked", "build --release --workspace --locked",
                "test --workspace --locked", "fmt --all -- --check",
                "clippy --workspace --all-targets --locked -- -D warnings", "audit"):
    checks.append((f"cargo {options}", ["cargo", *options.split()]))
records = []
for label, cmd in checks:
    item = dict(name=label, command=list(map(str, cmd)))
    if shutil.which(cmd[0]) is None:
        item.update(status="NOT EXECUTED", reason="executable unavailable", exit_code=None)
    else:
        try:
            proc = subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True, text=True, timeout=600)
            item.update(status="PASS" if proc.returncode == 0 else "FAIL",
                        exit_code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
        except subprocess.TimeoutExpired:
            item.update(status="TIMEOUT", exit_code=None)
    if label == "binary version" and item["status"] == "PASS":
        version = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"]["version"]
        if item["stdout"].strip() != "mn " + version:
            item.update(status="FAIL", reason=f"compiler does not report workspace version {version}")
    print(label, item["status"], flush=True)
    records.append(item)
data = dict(host=platform.platform(), python=platform.python_version(),
            compiler_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
            subject_tree=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,text=True).strip(),
            checks=records)
args.output.write_text(json.dumps(data, indent=2) + "\n")
sys.exit(int(any(r["status"] != "PASS" for r in records)))
