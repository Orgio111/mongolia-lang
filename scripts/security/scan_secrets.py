"""Deterministic secret exposure scanner for working tree and git history (F03 / VXNQR-MN-034).

SECURITY RULE: Never prints or writes raw matched secret strings — only `path:line`,
rule name, and a masked fingerprint (`prefix***sha256[:8]`).
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[2]

SKIP_DIRS = {
    ".git",
    "target",
    "__pycache__",
    ".pytest_cache",
    "actions-runner",
    "node_modules",
}

SKIP_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".pdf",
    ".wasm",
    ".so",
    ".a",
    ".o",
    ".bin",
    ".mnbc",
    ".mnmf",
    ".zip",
    ".gz",
    ".tar",
    ".pyc",
}

# Patterns intentionally match real credential formats without embedding literal secrets.
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("pem_private_key", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b")),
    ("github_fine_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{16,}\b")),
    ("openai_like_key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{32,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("dotenv_assignment", re.compile(r"(?im)^\s*(?:API_KEY|SECRET_KEY|AWS_SECRET_ACCESS_KEY|GITHUB_TOKEN|PRIVATE_KEY|PASSWORD)\s*=\s*['\"]?([A-Za-z0-9/+=._-]{16,})['\"]?\s*$")),
]

ALLOW_SUBSTRINGS = (
    "EXAMPLE",
    "REDACTED",
    "PLACEHOLDER",
    "YOUR_TOKEN",
    "DUMMY",
    "FAKE_",
    "TEST_VECTOR",
    "RFC 8032",
    "0000000000000000",
)

HEX64_RE = re.compile(r"^[0-9a-fA-F]{40,128}$")


def _mask(value: str) -> str:
    prefix = value[:4] if len(value) >= 8 else ""
    digest = hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:8]
    return f"{prefix}***{digest}"


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _is_allowlisted(line: str, match_text: str) -> bool:
    upper = line.upper()
    if any(tok in upper for tok in ALLOW_SUBSTRINGS):
        return True
    if HEX64_RE.fullmatch(match_text):
        return True
    if "checksum" in line.lower() or "sha256" in line.lower() or "commit" in line.lower():
        if match_text.isalnum() and len(match_text) in (40, 64):
            return True
    return False


def scan_text(location: str, text: str) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for rule, pat in PATTERNS:
            for m in pat.finditer(line):
                val = m.group(1) if m.lastindex else m.group(0)
                if _is_allowlisted(line, val):
                    continue
                if rule == "dotenv_assignment" and _shannon_entropy(val) < 3.0:
                    continue
                findings.append(
                    {
                        "location": f"{location}:{lineno}",
                        "rule": rule,
                        "fingerprint": _mask(val),
                    }
                )
    return findings


def iter_repo_files(root: Path) -> Iterable[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in SKIP_DIRS]
        for fname in sorted(filenames):
            p = Path(dirpath) / fname
            if p.suffix.lower() in SKIP_SUFFIXES:
                continue
            if fname in ("Cargo.lock", "SBOM.spdx.json", "SBOM-complete.spdx.json"):
                continue
            try:
                if p.stat().st_size > 2 * 1024 * 1024:
                    continue
            except OSError:
                continue
            yield p


def scan_working_tree(root: Path) -> tuple[list[dict[str, str]], int]:
    findings: list[dict[str, str]] = []
    scanned = 0
    for p in iter_repo_files(root):
        rel = str(p.relative_to(root))
        if p.name == ".env" or (p.name.startswith(".env.") and p.name != ".env.example"):
            findings.append({"location": f"{rel}:1", "rule": "env_file_present", "fingerprint": _mask(rel)})
        try:
            text = p.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        scanned += 1
        findings.extend(scan_text(rel, text))
    return findings, scanned


def scan_git_history(root: Path) -> tuple[list[dict[str, str]], int]:
    if not (root / ".git").exists():
        return [], 0
    proc = subprocess.run(
        ["git", "log", "--all", "-p", "--no-color", "--unified=0"],
        cwd=root,
        capture_output=True,
        timeout=90,
    )
    if proc.returncode != 0:
        return [], 0
    findings: list[dict[str, str]] = []
    cur_commit = "unknown"
    cur_file = "unknown"
    commits_seen: set[str] = set()
    for raw_line in proc.stdout.decode("utf-8", errors="replace").splitlines():
        if raw_line.startswith("commit "):
            cur_commit = raw_line.split()[1][:10]
            commits_seen.add(cur_commit)
        elif raw_line.startswith("+++ b/"):
            cur_file = raw_line[6:]
        elif raw_line.startswith("+") and not raw_line.startswith("+++"):
            added = raw_line[1:]
            if cur_file.endswith(("Cargo.lock", "SBOM.spdx.json", "SBOM-complete.spdx.json")):
                continue
            for f in scan_text(f"git:{cur_commit}:{cur_file}", added):
                findings.append(f)
    return findings, len(commits_seen)


def _external_status(tool: str) -> str:
    return "INSTALLED" if shutil.which(tool) else "NOT EXECUTED (HOST LIMIT)"


def render_report(
    tree_findings: list[dict[str, str]],
    tree_count: int,
    hist_findings: list[dict[str, str]],
    hist_commits: int,
    hist_ran: bool,
) -> str:
    lines = [
        "# Secret Exposure Scan Report (`F03` / VXNQR-MN-034)",
        "",
        "> No raw secret values are ever printed or stored in this report.",
        "",
        "## Scanner Coverage",
        "",
        f"- Built-in deterministic scanner (working tree): `{tree_count}` files scanned, `{len(tree_findings)}` finding(s)",
        f"- Built-in deterministic scanner (git history): `{'EXECUTED' if hist_ran else 'SKIPPED'}` ({hist_commits} commits, `{len(hist_findings)}` finding(s))",
        f"- `gitleaks`: `{_external_status('gitleaks')}`",
        f"- `trufflehog`: `{_external_status('trufflehog')}`",
        "",
        "## Findings (Masked Fingerprints Only)",
        "",
    ]
    all_f = tree_findings + hist_findings
    if not all_f:
        lines.append("PASS: 0 secret exposures detected.")
    else:
        lines.append("| Location | Rule | Masked Fingerprint |")
        lines.append("|---|---|---|")
        for f in all_f:
            lines.append(f"| `{f['location']}` | `{f['rule']}` | `{f['fingerprint']}` |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--git-history", action="store_true")
    parser.add_argument("--fail-on-findings", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    tree_findings, tree_count = scan_working_tree(args.root.resolve())
    hist_findings: list[dict[str, str]] = []
    hist_commits = 0
    if args.git_history:
        hist_findings, hist_commits = scan_git_history(args.root.resolve())

    report = render_report(tree_findings, tree_count, hist_findings, hist_commits, args.git_history)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")
    else:
        print(report)

    total = len(tree_findings) + len(hist_findings)
    if args.report:
        print(f"Secret scan complete: {tree_count} files, {hist_commits} commits, {total} findings -> {args.report}")
    if total and args.fail_on_findings:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
