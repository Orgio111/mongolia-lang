#!/usr/bin/env python3
"""Report locally available native, MLIR, OpenVINO, and target qualification inputs."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def resolve_command(name, directory=None):
    if directory:
        candidate = Path(directory) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which(name)


def command_version(name, directory=None, arguments=("--version",)):
    path = resolve_command(name, directory)
    if not path:
        return {"status": "MISSING", "path": None, "version": None}
    try:
        result = subprocess.run(
            [path, *arguments],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        output = (result.stdout or "") + (result.stderr or "")
        version = output.strip().splitlines()[0] if output.strip() else None
        status = "AVAILABLE" if result.returncode == 0 else "BROKEN"
    except (OSError, subprocess.SubprocessError) as error:
        version = None
        status = "BROKEN"
        output = str(error)
    return {
        "status": status,
        "path": path,
        "version": version,
        "error": output if status == "BROKEN" else None,
    }


def main():
    openvino_root = os.environ.get("OPENVINO_ROOT")
    sdk = Path(openvino_root) if openvino_root else None
    sdk_files = {
        "header": sdk / "include/openvino/c/openvino.h" if sdk is not None else None,
        "library": sdk / "libs/libopenvino_c.so.2540" if sdk is not None else None,
    }
    openvino_available = bool(
        sdk is not None
        and all(path is not None and path.is_file() for path in sdk_files.values())
    )

    mlir_directory = os.environ.get("MN_MLIR_TOOLS")
    mlir_names = ("mlir-opt", "mlir-cpu-runner", "mlir-translate", "opt", "llc")
    mlir_tools = {name: command_version(name, mlir_directory) for name in mlir_names}
    mlir_available = all(
        info["status"] == "AVAILABLE" and "19.1.7" in (info["version"] or "")
        for info in mlir_tools.values()
    )

    rustup = shutil.which("rustup")
    if rustup:
        targets = subprocess.run(
            [rustup, "target", "list", "--installed"],
            capture_output=True,
            text=True,
            check=False,
        )
        installed_targets = targets.stdout.split() if targets.returncode == 0 else []
    else:
        installed_targets = []
    result = {
        "status": "PASS" if openvino_available and mlir_available else "BLOCKED",
        "openvino": {
            "status": "AVAILABLE" if openvino_available else "BLOCKED",
            "root": openvino_root or None,
            "files": {name: str(path) if path else None for name, path in sdk_files.items()},
            "reason": None if openvino_available else "OPENVINO_ROOT or required C SDK files are unavailable",
        },
        "mlir": {
            "status": "AVAILABLE" if mlir_available else "BLOCKED",
            "tool_directory": mlir_directory,
            "tools": mlir_tools,
        },
        "native_tools": {
            "clang": command_version("clang"),
            "scan-build": command_version("scan-build", arguments=("--help",)),
        },
        "rust_targets": installed_targets,
        "qualification": {
            "default_linux": "AVAILABLE" if "x86_64-unknown-linux-gnu" in installed_targets else "BLOCKED",
            "cross_platform": "AVAILABLE" if len(installed_targets) > 1 else "NOT EXECUTED",
            "openvino_execution": "AVAILABLE" if openvino_available else "BLOCKED",
            "mlir_execution": "AVAILABLE" if mlir_available else "BLOCKED",
        },
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
