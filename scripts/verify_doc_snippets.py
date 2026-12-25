#!/usr/bin/env python3
"""Extract all fenced ```mn blocks from v1.0.0 docs and verify each via `mn check`."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MN = ROOT / "target/release/mn"

DOCS = [
    ROOT / "README.md",
    ROOT / "docs/GETTING_STARTED.md",
    ROOT / "docs/COMPILER_ARCHITECTURE.md",
    ROOT / "docs/GPU_GUIDE.md",
    ROOT / "docs/AI_ENGINE_GUIDE.md",
    ROOT / "docs/ECOSYSTEM_GUIDE.md",
    ROOT / "docs/RELEASE_NOTES_v1.0.md",
    ROOT / "docs/SPEC_v1.0.md",
]

PATTERN = re.compile(r"```mn\n(.*?)```", re.DOTALL)


def main() -> None:
    if not MN.is_file():
        raise SystemExit(f"missing {MN}; run cargo build --release --workspace --offline")
    checked = 0
    failed = 0
    with tempfile.TemporaryDirectory(prefix="mn-doc-check-") as td:
        tmp = Path(td)
        for doc in DOCS:
            if not doc.is_file():
                continue
            text = doc.read_text(encoding="utf-8")
            for idx, match in enumerate(PATTERN.finditer(text), start=1):
                code = match.group(1)
                f = tmp / f"{doc.stem}_{idx}.mn"
                f.write_text(code, encoding="utf-8")
                res = subprocess.run([str(MN), "check", str(f)], capture_output=True, text=True)
                checked += 1
                if res.returncode != 0:
                    failed += 1
                    print(f"FAIL {doc.relative_to(ROOT)} block #{idx}:\n{res.stderr}", file=sys.stderr)
    print(f"Verified {checked - failed}/{checked} fenced ```mn snippets.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
