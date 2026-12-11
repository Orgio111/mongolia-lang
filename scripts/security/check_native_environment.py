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
        if candidate.is_file() and candidate.stat().st_size > 0 and os.access(candidate, os.X_OK):
            return str(candidate)
        return None
    return shutil.which(name)


def command_version(name, directory=None, arguments=("--version",)):
    path = resolve_command(name, directory)
    if not path:
        return {"status": "MISSING", "path": None, "version": None, "error": None}
    try:
        result = subprocess.run(
            [path, *arguments],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        output = (result.stdout or "") + (result.stderr or "")
        version = output.strip() if output.strip() else None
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
    sdk_files = {}
    sdk_layout = None
    if sdk is not None:
        layouts = (
            ("include-libs", sdk / "include", sdk / "libs"),
            ("include-lib-intel64", sdk / "include", sdk / "lib/intel64"),
            ("runtime", sdk / "runtime/include", sdk / "runtime/lib/intel64"),
        )
        for name, include, library_dir in layouts:
            header = include / "openvino/c/openvino.h"
            c_library = library_dir / "libopenvino_c.so.2540"
            core_library = library_dir / "libopenvino.so.2540"
            if header.is_file() and c_library.is_file() and core_library.is_file():
                sdk_layout = name
                sdk_files = {
                    "header": header,
                    "c_library": c_library,
                    "core_library": core_library,
                }
                break
    openvino_available = sdk_layout is not None

    mlir_directory = os.environ.get("MN_MLIR_TOOLS")
    mlir_names = (
        "mlir-opt",
        "mlir-cpu-runner",
        "mlir-translate",
        "opt",
        "llc",
        "clang",
    )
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
        "scope": "native dependency preflight only; this does not execute OpenVINO or MLIR workloads",
        "openvino": {
            "status": "AVAILABLE" if openvino_available else "BLOCKED",
            "root": openvino_root or None,
            "layout": sdk_layout,
            "files": {name: str(path) for name, path in sdk_files.items()},
            "reason": None if openvino_available else "OPENVINO_ROOT or required OpenVINO C SDK header/core/C libraries are unavailable",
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
            "cross_platform": "NOT_EXECUTED",
            "installed_target_inputs": "AVAILABLE" if len(installed_targets) > 1 else "NOT EXECUTED",
            "openvino_sdk_preflight": "PASS" if openvino_available else "BLOCKED",
            "mlir_toolchain_preflight": "PASS" if mlir_available else "BLOCKED",
            "openvino_execution": "NOT_EXECUTED",
            "mlir_execution": "NOT_EXECUTED",
            "physical_gpu_npu": "NOT_QUALIFIED",
        },
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
