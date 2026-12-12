"""Offline package driver for Mongolia. Requires Python 3.11+."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib

NAME = re.compile(r"[a-z][a-z0-9_]{0,62}")
VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
COMMAND_TIMEOUT_SECONDS = 120


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, limit):
    require(not path.is_symlink() and path.is_file(), f"expected regular file: {path}")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    require(len(data) <= limit, f"file too large: {path}")
    return data


def directory(root, relative):
    require(isinstance(relative, str) and all(
        re.fullmatch(r"[a-zA-Z0-9_-]+", p) for p in relative.split("/")
    ), f"invalid package path: {relative!r}")
    for part in relative.split("/"):
        root = root / part
        require(not root.is_symlink() and root.is_dir(), f"invalid directory: {root}")
    return root


def resolve(root):
    root = Path(root)
    require(root.is_dir() and not root.is_symlink(), "package root must be a regular directory")
    files, packages, active = {}, {}, set()
    used = count = entries = 0

    def source(path, target):
        nonlocal used, count
        require(target not in files, f"module collision: {target}")
        data = read(path, 1 << 20)
        data.decode("utf-8")
        used += len(data)
        count += 1
        require(used <= 8 << 20 and count <= 512, "package graph source limit")
        files[target] = data
        return hashlib.sha256(data).hexdigest()

    def visit(folder, expected=None, depth=0):
        require(folder not in active, "cyclic package dependency")
        require(depth < 32, "package graph limit")
        raw = read(folder / "mn.toml", 65536)
        manifest = tomllib.loads(raw.decode())
        require(set(manifest) <= {"package", "dependencies"}, "unknown manifest section")
        pkg = manifest.get("package")
        require(isinstance(pkg, dict) and set(pkg) == {"name", "version"}, "invalid package identity")
        name, version = pkg["name"], pkg["version"]
        require(isinstance(name, str) and NAME.fullmatch(name) and name != "std", "invalid name")
        require(isinstance(version, str) and VERSION.fullmatch(version), "invalid version")
        require(expected is None or (name, version) == expected, "dependency identity mismatch")
        location = folder.relative_to(root).as_posix()
        if name in packages:
            require(packages[name]["path"] == location, f"conflicting sources for {name}")
            return
        require(len(packages) < 128, "package count limit")
        active.add(folder)
        deps = manifest.get("dependencies", {})
        require(isinstance(deps, dict) and len(deps) <= 64, "invalid dependency table")
        hashes = {}
        packages[name] = dict(path=location, version=version, dependencies=sorted(deps),
                              manifest=hashlib.sha256(raw).hexdigest(), sources=hashes)
        if expected:
            entry = directory(folder, "src") / "lib.mn"
            hashes["src/lib.mn"] = source(entry, f"src/{name}.mn")
        else:
            def collect(base, prefix, level=0):
                nonlocal entries
                require(level <= 16, "source nesting limit")
                for item in sorted(base.iterdir(), key=lambda path: path.name):
                    entries += 1
                    require(entries <= 2048, "source directory entry limit")
                    require(not item.is_symlink(), "symlink in source tree")
                    if item.is_dir():
                        collect(item, prefix / item.name, level + 1)
                    elif item.suffix == ".mn":
                        key = (prefix / item.name).as_posix()
                        hashes[key] = source(item, key)
            src = folder / "src"
            require(not src.is_symlink(), "symlink in source directory")
            if src.exists():
                collect(directory(folder, "src"), Path("src"))
                require("src/main.mn" in hashes, "root package requires src/main.mn")
            else:
                hashes["main.mn"] = source(folder / "main.mn", "src/main.mn")
            tests = folder / "tests"
            require(not tests.is_symlink(), "symlink in tests directory")
            if tests.exists():
                collect(directory(folder, "tests"), Path("tests"))
        for alias, spec in sorted(deps.items()):
            require(NAME.fullmatch(alias) and isinstance(spec, dict) and
                    set(spec) in ({"version", "path"}, {"version"}), "invalid dependency")
            wanted = spec["version"]
            require(isinstance(wanted, str) and VERSION.fullmatch(wanted), "expected exact version")
            if "path" in spec:
                dest = directory(root, spec["path"])
            else:
                dest = directory(root, f"registry/{alias}")
                dest = dest / wanted
                require(not dest.is_symlink() and dest.is_dir(), "missing local registry version")
            visit(dest, (alias, wanted), depth + 1)
        active.remove(folder)

    visit(root)
    lock = json.dumps(dict(format=1, packages=packages), sort_keys=True, indent=2) + "\n"
    encoded = lock.encode()
    require(len(encoded) <= 1 << 20, "lock exceeds size limit")
    return encoded, dict(sorted(files.items()))


def replace(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["lock", "verify", "build", "test"])
    parser.add_argument("project", type=Path)
    parser.add_argument("--compiler", default="mn")
    args = parser.parse_args()
    require(not args.project.is_symlink(), "package root cannot be a symlink")
    root = args.project.resolve(strict=True)
    require(root.is_dir(), "package project must be a directory")
    lock, files = resolve(root)
    path = root / "mn.lock"
    if args.command == "lock":
        replace(path, lock)
        return 0
    require(read(path, 1 << 20) == lock, "mn.lock differs from the resolved sources")
    if args.command == "verify":
        return 0
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp)
        (stage / "mn.toml").touch()
        for key, data in files.items():
            target = stage / key
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        subprocess.run(
            [args.compiler, args.command, str(stage)],
            check=True,
            timeout=COMMAND_TIMEOUT_SECONDS,
        )
        if args.command == "build":
            replace(root / "main.mnbc", read(stage / "src/main.mnbc", 16 << 20))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        ValueError,
        OSError,
        RecursionError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ) as error:
        sys.exit(f"mn-package: {error}")
