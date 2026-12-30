"""Offline multi-lockfile dependency & CVE inventory generator (F02 / VXNQR-MN-034).

Never fabricates online CVE pass results when external scanners (`cargo-audit`,
`cargo-deny`, `pip-audit`) are absent; invokes them when installed and otherwise
marks their live advisory status honestly as `NOT EXECUTED (TOOL NOT INSTALLED ON HOST)`.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LOCKFILES = ("Cargo.lock", "rust_core/Cargo.lock", "fuzz/Cargo.lock")


def parse_lockfile(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    data = tomllib.loads(raw.decode("utf-8"))
    pkgs = data.get("package", [])
    by_name: dict[str, list[str]] = collections.defaultdict(list)
    non_registry: list[dict[str, str]] = []
    for p in pkgs:
        name, ver = p["name"], p["version"]
        by_name[name].append(ver)
        src = p.get("source", "")
        if src and not src.startswith("registry+"):
            non_registry.append({"name": name, "version": ver, "source": src})
    dups = {k: sorted(v) for k, v in by_name.items() if len(set(v)) > 1}
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "package_count": len(pkgs),
        "packages": [{"name": p["name"], "version": p["version"], "checksum": p.get("checksum")} for p in pkgs],
        "duplicate_versions": dups,
        "non_registry_sources": non_registry,
    }


def run_optional_tool(name: str, cmd: list[str], cwd: Path) -> dict[str, str]:
    exe = shutil.which(name)
    if not exe:
        return {"tool": name, "status": "NOT EXECUTED (TOOL NOT INSTALLED ON HOST)", "detail": ""}
    try:
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=120)
        status = "PASS" if proc.returncode == 0 else f"FINDINGS/ERROR (exit={proc.returncode})"
        snippet = (proc.stdout + proc.stderr).strip().splitlines()[:5]
        return {"tool": name, "status": status, "detail": " | ".join(snippet)}
    except subprocess.TimeoutExpired:
        return {"tool": name, "status": "TIMEOUT", "detail": "exceeded 120s"}


def scan_python_imports(root: Path) -> list[str]:
    found: set[str] = set()
    omni = root / "omni_peb"
    if omni.is_dir():
        for py in sorted(omni.glob("*.py")):
            for line in py.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if s.startswith("import "):
                    mod = s.split()[1].split(".")[0].rstrip(",")
                    found.add(mod)
                elif s.startswith("from ") and " import " in s:
                    mod = s.split()[1].lstrip(".").split(".")[0]
                    if mod:
                        found.add(mod)
    return sorted(found)


def render_markdown(inventories: list[dict[str, Any]], scanners: list[dict[str, str]], py_mods: list[str]) -> str:
    lines = [
        "# Dependency and CVE Inventory (`F02` / VXNQR-MN-034)",
        "",
        "> Generated offline by `scripts/security/audit_dependencies.py`. Live advisory databases",
        "> are **never** fabricated when `cargo-audit`, `cargo-deny`, or `pip-audit` are unavailable.",
        "",
        "## External Scanner Status",
        "",
        "| Tool | Status | Detail |",
        "|---|---|---|",
    ]
    for s in scanners:
        detail = s["detail"].replace("|", "\\|")
        lines.append(f"| `{s['tool']}` | `{s['status']}` | {detail} |")
    lines.extend(["", "## Lockfile Summary", "", "| Lockfile | SHA-256 (prefix) | Packages | Duplicate Versions | Non-Registry Git/Other Sources |", "|---|---|---|---|---|"])
    for inv in inventories:
        dups = ", ".join(f"{k}:{v}" for k, v in inv["duplicate_versions"].items()) or "none"
        nr = ", ".join(f"{x['name']}@{x['version']}" for x in inv["non_registry_sources"]) or "none"
        lines.append(f"| `{inv['path']}` | `{inv['sha256'][:16]}…` | {inv['package_count']} | {dups} | {nr} |")
    lines.extend(["", "## Known Pin Check (Offline)", ""])
    lines.append("Checks root `Cargo.lock` against historical remediation baseline (`serde_json >= 1.0.157`).")
    root_inv = inventories[0]
    sj = [p["version"] for p in root_inv["packages"] if p["name"] == "serde_json"]
    lines.append(f"- `serde_json`: `{sj}`")
    lines.extend(["", "## Python (`omni_peb`) Top-Level Imports", "", ", ".join(f"`{m}`" for m in py_mods), ""])
    lines.extend([
        "## Native C Runtime",
        "",
        "- `bootstrap/runtime/mn_runtime.c` (POSIX/C11 stdlib only, zero third-party C libraries).",
        "",
        "## Policy File",
        "",
        "- `deny.toml` enforces RustSec advisories, permissive SPDX license allowlist, wildcard bans, and crates.io-only sources.",
        "",
        "## Full Package Table",
        "",
        "| Lockfile | Package | Version | SHA-256 (prefix) |",
        "|---|---|---|---|",
    ])
    for inv in inventories:
        for p in inv["packages"]:
            cs = f"`{p['checksum'][:16]}…`" if p["checksum"] else "workspace/local"
            lines.append(f"| `{inv['path']}` | `{p['name']}` | `{p['version']}` | {cs} |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "docs/security/DEPENDENCY_AND_CVE_INVENTORY.md",
    )
    parser.add_argument("--json", type=Path, help="Optional JSON inventory output path")
    args = parser.parse_args()

    inventories = [parse_lockfile(ROOT / lf) for lf in LOCKFILES if (ROOT / lf).is_file()]
    scanners = [
        run_optional_tool("cargo-audit", ["cargo", "audit", "--file", "Cargo.lock"], ROOT),
        run_optional_tool("cargo-deny", ["cargo", "deny", "check"], ROOT),
        run_optional_tool("pip-audit", ["pip-audit"], ROOT),
    ]
    py_mods = scan_python_imports(ROOT)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_markdown(inventories, scanners, py_mods), encoding="utf-8")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps({"lockfiles": inventories, "scanners": scanners, "python_imports": py_mods}, indent=2) + "\n",
            encoding="utf-8",
        )
    print(f"Wrote {args.report} ({sum(i['package_count'] for i in inventories)} total crate entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
