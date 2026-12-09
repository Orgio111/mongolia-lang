#!/usr/bin/env python3
"""Report locally available native, MLIR, OpenVINO, and target qualification inputs."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def command_version(command):
    path = shutil.which(command)
    if not path:
        return {"status": "MISSING", "path": None, "version": None}
    try:
        result = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=10)
        version = (result.stdout or result.stderr).strip().splitlines()[0] if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        version = None
    return {"status": "AVAILABLE", "path": path, "version": version}


def main():
    openvino_root = os.environ.get("OPENVINO_ROOT")
    targets = subprocess.run(["rustup", "target", "list", "--installed"], capture_output=True, text=True)
    installed_targets = targets.stdout.split() if targets.returncode == 0 else []
    result = {
        "status": "PASS",
        "openvino": {
            "status": "AVAILABLE" if openvino_root and Path(openvino_root).exists() else "BLOCKED",
            "root": openvino_root or None,
            "reason": None if openvino_root and Path(openvino_root).exists() else "OPENVINO_ROOT is unset or does not exist",
        },
        "mlir": {
            "status": "PASS" if shutil.which("mlir-opt") else "BLOCKED",
            "mlir_opt": command_version("mlir-opt"),
        },
        "native_tools": {name: command_version(name) for name in ("clang", "scan-build")},
        "rust_targets": installed_targets,
        "qualification": {
            "default_linux": "AVAILABLE" if "x86_64-unknown-linux-gnu" in installed_targets else "BLOCKED",
            "cross_platform": "AVAILABLE" if len(installed_targets) > 1 else "NOT EXECUTED",
            "openvino_execution": "BLOCKED",
            "mlir_execution": "PASS" if shutil.which("mlir-opt") else "BLOCKED",
        },
    }
    if result["mlir"]["status"] == "BLOCKED" or result["openvino"]["status"] == "BLOCKED":
        result["status"] = "BLOCKED"
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
