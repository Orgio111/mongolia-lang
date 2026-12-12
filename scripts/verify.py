#!/usr/bin/env python3
"""Build and test the workspace, then check each example through the CLI."""
import json
import os
import subprocess
import sys
from pathlib import Path

from project_examples import verify_projects

ROOT = Path(__file__).resolve().parents[1]


def cargo_command(*args):
    """Run Cargo without user-global wrapper/nightly flags leaking into checks."""
    return [
        "cargo",
        "--config",
        'build.rustc-wrapper=""',
        "--config",
        "target.x86_64-unknown-linux-gnu.rustflags=[]",
        *args,
    ]


def cargo_environment():
    environment = os.environ.copy()
    environment.update(
        {
            "CARGO_BUILD_RUSTC_WRAPPER": "",
            "RUSTC_WRAPPER": "",
            "RUSTFLAGS": "",
        }
    )
    return environment


def main():
    for arguments in (
        ["build", "--workspace", "--locked"],
        ["test", "--workspace", "--locked"],
        ["fmt", "--all", "--", "--check"],
        ["clippy", "--locked", "--workspace", "--all-targets", "--", "-D", "warnings"],
    ):
        command = cargo_command(*arguments)
        print("$", *command, flush=True)
        subprocess.run(command, cwd=ROOT, env=cargo_environment(), check=True)

    cases = json.loads((ROOT / "verification/examples.json").read_text(encoding="utf-8"))
    sources = sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / "examples").rglob("*.mn"))
    metadata = subprocess.check_output(
        cargo_command("metadata", "--no-deps", "--format-version", "1"),
        cwd=ROOT,
        env=cargo_environment(),
    )
    target = Path(json.loads(metadata)["target_directory"])
    binary = target / "debug" / ("mn.exe" if os.name == "nt" else "mn")
    projects = verify_projects(ROOT, binary)
    package_environment = cargo_environment()
    package_environment["MN_TEST_COMPILER"] = str(binary)
    subprocess.run(
        [sys.executable, "-m", "unittest", "-v", "scripts/test_mn_package.py"],
        cwd=ROOT,
        env=package_environment,
        check=True,
    )
    if sorted([case["file"] for case in cases]+list(projects)) != sources:
        raise SystemExit("Update verification/examples.json to cover every .mn example exactly once")

    for case in cases:
        source = case["file"]
        language = "mn" if source.endswith("_mn.mn") else "en"
        command = cargo_command("run", "--locked", "--quiet", "-p", "mn-cli", "--",
                                "run", source, "--lang", language)
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=cargo_environment(),
            capture_output=True,
            encoding="utf-8",
            check=False,
        )
        actual = (result.returncode, result.stdout, result.stderr)
        expected = (case["exit_code"], case["stdout"], case["stderr"])
        if actual != expected:
            raise SystemExit(f"{source}\nexpected {expected!r}\nobserved {actual!r}")
        print(f"PASS {source}")


if __name__ == "__main__":
    main()
