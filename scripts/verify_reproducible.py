"""Compare locked release binaries built offline in independent absolute source/target trees."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def build(directory, mlir):
    directory.mkdir()
    for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml"):
        shutil.copy2(ROOT / name, directory / name)
    shutil.copytree(ROOT / "crates", directory / "crates")
    shutil.copytree(ROOT / "std", directory / "std")
    cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")).resolve()
    flags = [f"--remap-path-prefix={directory}=/mn", f"--remap-path-prefix={cargo_home}=/cargo"]
    env = dict(os.environ, CARGO_NET_OFFLINE="true", CARGO_INCREMENTAL="0",
               CARGO_TARGET_DIR=str(directory / "target"),
               CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags), SOURCE_DATE_EPOCH="0")
    features = ["--features", "mn-cli/mlir"] if mlir else []
    subprocess.run(["cargo", "build", "--workspace", "--locked", "--release", "--offline", *features],
                   cwd=directory, env=env, check=True)
    outputs = {}
    for name in ("mn", "mn-train"):
        binary = directory / "target/release" / (name + (".exe" if os.name == "nt" else ""))
        outputs[name] = {"bytes": binary.stat().st_size,
                         "sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}
        if mlir and name == "mn":
            source = directory / "matmul.mn"
            shutil.copy2(ROOT / "examples/matmul.mn", source)
            module = subprocess.check_output([binary, "emit-mlir", source], cwd=directory, env=env)
            outputs["matmul.mlir"] = {"bytes": len(module), "sha256": hashlib.sha256(module).hexdigest()}
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlir", action="store_true", help="include the feature binary and its verified IR")
    enabled = parser.parse_args().mlir
    with tempfile.TemporaryDirectory() as tmp:
        a = build(Path(tmp) / "tree-one", enabled)
        b = build(Path(tmp) / "longer-source-path-two", enabled)
    print(json.dumps({"rust": subprocess.check_output(["rustc", "-vV"], cwd=ROOT, text=True),
                      "first": a, "second": b, "equal": a == b}, indent=2))
    if a != b:
        raise SystemExit("Release binaries differ")
