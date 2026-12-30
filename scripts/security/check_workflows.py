#!/usr/bin/env python3
"""Strict GitHub Actions workflow security scanner (stdlib-only, zero PyYAML dependency).

Enforces:
- Immutable 40-char SHA pinning on third-party actions and remote reusable workflows.
- No pull_request_target or untrusted triggers reaching self-hosted runners (static, list,
  matrix, or expression-based runs-on).
- Trusted schedule/workflow_dispatch self-hosted jobs require explicit repository_owner
  and branch/event guards.
- Least-privilege top-level and job-level permissions (no write-all; no write permissions
  on untrusted triggers except scoped workflow_dispatch main attestation jobs).
- Reusable workflow safety (local target existence, policy recursion, no `secrets: inherit`).
- `actions/checkout` must set `persist-credentials: false`.
- No secret/token printing or unsafe `${{ github.event.* }}` interpolation in `run:`.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = ROOT / ".github" / "workflows"
SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
UNTRUSTED_TRIGGERS = {"pull_request", "pull_request_target", "issue_comment", "discussion", "fork"}
TRUSTED_ONLY_TRIGGERS = {"schedule", "workflow_dispatch"}
SCOPED_WRITE_ALLOWLIST = {"id-token", "attestations"}
UNSAFE_RUN_EXPR_RE = re.compile(
    r"\$\{\{\s*(?:"
    r"github\.event\.(?:issue|pull_request|comment|review|discussion|commits|head_commit|inputs)\b"
    r"|github\.head_ref\b"
    r")"
)
SECRET_PRINT_RE = re.compile(r"(?i)\b(?:echo|printf|cat)\b.*(?:secrets\.|github\.token)")
REUSABLE_LOCAL_RE = re.compile(r"^\./\.github/workflows/[^\s@]+\.(?:ya?ml)$")
REUSABLE_REMOTE_RE = re.compile(r"^[^/\s]+/[^/\s]+/\.github/workflows/[^\s@]+\.(?:ya?ml)(?:@(\S+))?$")


def _strip_comment(line: str) -> str:
    in_s = False
    in_d = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif ch == "#" and not in_s and not in_d:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _parse_scalar(val: str) -> Any:
    val = val.strip()
    if val == "":
        return None
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in _split_flow(inner)]
    if val.startswith("{") and val.endswith("}"):
        inner = val[1:-1].strip()
        out: dict[str, Any] = {}
        if not inner:
            return out
        for part in _split_flow(inner):
            if ":" in part:
                k, v = part.split(":", 1)
                out[_unquote(k.strip())] = _parse_scalar(v)
        return out
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    return _unquote(val)


def _split_flow(text: str) -> list[str]:
    items: list[str] = []
    cur: list[str] = []
    depth = 0
    in_s = False
    in_d = False
    for ch in text:
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif not in_s and not in_d:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                items.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    if cur:
        items.append("".join(cur).strip())
    return items


def _unquote(s: str) -> str:
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1]
    return s


def _parse_yaml_subset(text: str) -> dict[str, Any]:
    """Parse indentation-based YAML structures relevant to GitHub Actions workflows."""
    raw_lines = text.splitlines()
    tokens: list[tuple[int, str, int]] = []
    i = 0
    while i < len(raw_lines):
        raw = raw_lines[i]
        stripped = _strip_comment(raw).rstrip()
        if not stripped.strip():
            i += 1
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        content = stripped.lstrip(" ")
        # Collect literal/folded block scalars (`|` / `>`).
        if re.search(r":\s*[|>][-+]?\s*$", content):
            key_part = content.rsplit(":", 1)[0]
            block_lines: list[str] = []
            i += 1
            block_indent: int | None = None
            while i < len(raw_lines):
                nxt = raw_lines[i]
                if not nxt.strip():
                    block_lines.append("")
                    i += 1
                    continue
                n_ind = len(nxt) - len(nxt.lstrip(" "))
                if n_ind <= indent:
                    break
                if block_indent is None:
                    block_indent = n_ind
                block_lines.append(nxt[block_indent:])
                i += 1
            encoded = json.dumps("\n".join(block_lines))
            tokens.append((indent, f"{key_part}: {encoded}", i))
            continue
        tokens.append((indent, content, i + 1))
        i += 1

    def parse_block(pos: int, base_indent: int) -> tuple[Any, int]:
        if pos >= len(tokens):
            return None, pos
        if tokens[pos][1].startswith("- ") or tokens[pos][1] == "-":
            arr: list[Any] = []
            while pos < len(tokens):
                ind, line, lineno = tokens[pos]
                if ind < base_indent or (ind == base_indent and not (line.startswith("- ") or line == "-")):
                    break
                if ind > base_indent:
                    break
                rest = line[1:].strip()
                pos += 1
                if not rest:
                    if pos < len(tokens) and tokens[pos][0] > ind:
                        item, pos = parse_block(pos, tokens[pos][0])
                        arr.append(item)
                    else:
                        arr.append(None)
                elif ":" in rest and not (rest.startswith("{") or rest.startswith("[") or rest.startswith(("'", '"'))):
                    k, v = rest.split(":", 1)
                    obj: dict[str, Any] = {}
                    v_s = v.strip()
                    if v_s == "":
                        if pos < len(tokens) and tokens[pos][0] > ind:
                            child, pos = parse_block(pos, tokens[pos][0])
                            obj[_unquote(k.strip())] = child
                        else:
                            obj[_unquote(k.strip())] = None
                    else:
                        obj[_unquote(k.strip())] = _parse_scalar(v_s)
                    if pos < len(tokens) and tokens[pos][0] > ind:
                        extra, pos = parse_block(pos, tokens[pos][0])
                        if isinstance(extra, dict):
                            obj.update(extra)
                    arr.append(obj)
                else:
                    arr.append(_parse_scalar(rest))
            return arr, pos

        mapping: dict[str, Any] = {}
        while pos < len(tokens):
            ind, line, _ = tokens[pos]
            if ind < base_indent or ind > base_indent:
                break
            if line.startswith("- ") or line == "-":
                break
            if ":" not in line:
                pos += 1
                continue
            k, v = line.split(":", 1)
            key = _unquote(k.strip())
            v_s = v.strip()
            pos += 1
            if v_s == "":
                if pos < len(tokens) and tokens[pos][0] > ind:
                    child, pos = parse_block(pos, tokens[pos][0])
                    mapping[key] = child
                else:
                    mapping[key] = None
            else:
                mapping[key] = _parse_scalar(v_s)
        return mapping, pos

    parsed, _ = parse_block(0, tokens[0][0] if tokens else 0)
    return parsed if isinstance(parsed, dict) else {}


def _extract_triggers(doc: dict[str, Any]) -> set[str]:
    on_val = doc.get("on")
    if isinstance(on_val, str):
        return {on_val}
    if isinstance(on_val, list):
        return {str(x) for x in on_val}
    if isinstance(on_val, dict):
        return {str(k) for k in on_val.keys()}
    return set()


def _flatten_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_flatten_strings(item))
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_flatten_strings(v))
    return out


def _job_uses_self_hosted(job: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    runs_on = job.get("runs-on")
    if runs_on is None:
        return False, reasons
    flat = _flatten_strings(runs_on)
    if any("self-hosted" in s.lower() for s in flat):
        reasons.append(f"runs-on directly specifies self-hosted ({runs_on!r})")
    # Check matrix expansion when runs-on references matrix.*
    matrix = (job.get("strategy") or {}).get("matrix") if isinstance(job.get("strategy"), dict) else None
    if isinstance(matrix, dict) and any("matrix." in s for s in flat):
        for m_val in _flatten_strings(matrix):
            if "self-hosted" in m_val.lower():
                reasons.append(f"matrix runner references self-hosted ({m_val!r})")
                break
    # Flag non-matrix dynamic runner expressions (cannot be statically proven GitHub-hosted).
    for s in flat:
        if "${{" in s and "matrix." not in s:
            reasons.append(f"dynamic runs-on expression is disallowed ({s!r})")
    return bool(reasons), reasons


def _check_permissions(
    label: str,
    perms: Any,
    triggers: set[str],
    job_if: str,
    errors: list[str],
) -> None:
    if perms is None:
        return
    if isinstance(perms, str):
        if perms.lower() in {"write-all", "write"}:
            errors.append(f"{label}: overly broad permission '{perms}'")
        return
    if not isinstance(perms, dict):
        return
    has_untrusted = bool(triggers & UNTRUSTED_TRIGGERS)
    trusted_dispatch_main = (
        triggers.issubset(TRUSTED_ONLY_TRIGGERS)
        and "refs/heads/main" in job_if
        and "workflow_dispatch" in triggers
    )
    for scope, level in perms.items():
        if str(level).lower() == "write":
            if has_untrusted:
                errors.append(f"{label}: write permission '{scope}: write' rejected on untrusted trigger(s)")
            elif not (trusted_dispatch_main and scope in SCOPED_WRITE_ALLOWLIST):
                errors.append(
                    f"{label}: write permission '{scope}: write' requires trusted workflow_dispatch refs/heads/main guard and allowlisted scope"
                )


def check_workflow_text(
    relative: str,
    text: str,
    *,
    workflow_dir: Path | None = None,
    _seen: set[str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    seen = set() if _seen is None else set(_seen)
    seen.add(relative)
    workflow: dict[str, Any] = {
        "file": relative,
        "actions": 0,
        "checkout_credentials_disabled": 0,
        "self_hosted_jobs": 0,
    }

    doc = _parse_yaml_subset(text)
    triggers = _extract_triggers(doc)

    # Top-level permissions mandatory & checked
    if "permissions" not in doc or doc.get("permissions") is None:
        errors.append(f"{relative}: missing top-level permissions")
    else:
        _check_permissions(f"{relative} (top-level)", doc.get("permissions"), triggers, "", errors)

    # pull_request_target is strictly prohibited
    if "pull_request_target" in triggers or re.search(r"(?m)^\s*pull_request_target\s*:", text):
        errors.append(f"{relative}: pull_request_target is not permitted")

    has_untrusted = bool(triggers & UNTRUSTED_TRIGGERS)
    jobs = doc.get("jobs")
    if isinstance(jobs, dict):
        for job_name, job_obj in jobs.items():
            if not isinstance(job_obj, dict):
                continue
            jlabel = f"{relative}:job.{job_name}"
            job_if = str(job_obj.get("if") or "")
            if "permissions" in job_obj:
                _check_permissions(jlabel, job_obj.get("permissions"), triggers, job_if, errors)

            # Check secrets: inherit on reusable workflow calls
            if str(job_obj.get("secrets") or "").strip().lower() == "inherit":
                errors.append(f"{jlabel}: 'secrets: inherit' is forbidden")

            # Reusable workflow check at job level
            job_uses = job_obj.get("uses")
            if isinstance(job_uses, str):
                ref = job_uses.strip()
                if REUSABLE_LOCAL_RE.match(ref):
                    if workflow_dir is not None:
                        target_path = workflow_dir / Path(ref).name
                        if not target_path.is_file():
                            errors.append(f"{jlabel}: local reusable workflow missing: {ref}")
                        elif ref not in seen:
                            t_rel = f".github/workflows/{target_path.name}"
                            _, sub_errs = check_workflow_text(
                                t_rel,
                                target_path.read_text(encoding="utf-8"),
                                workflow_dir=workflow_dir,
                                _seen=seen,
                            )
                            for se in sub_errs:
                                errors.append(f"{jlabel} -> reusable {se}")
                            if has_untrusted and any("self-hosted" in se.lower() for se in sub_errs):
                                errors.append(f"{jlabel}: untrusted trigger cannot call self-hosted reusable workflow {ref}")
                elif REUSABLE_REMOTE_RE.match(ref):
                    if "@" not in ref:
                        errors.append(f"{jlabel}: remote reusable workflow missing SHA pin: {ref}")
                    else:
                        _, rev = ref.rsplit("@", 1)
                        if not SHA_RE.fullmatch(rev):
                            errors.append(f"{jlabel}: remote reusable workflow {ref} is not pinned to a 40-char SHA")
                else:
                    errors.append(f"{jlabel}: invalid reusable workflow reference: {ref}")

            # Check self-hosted runner policy (static, list, matrix, dynamic expression)
            is_sh, sh_reasons = _job_uses_self_hosted(job_obj)
            if is_sh:
                workflow["self_hosted_jobs"] += 1
                if has_untrusted:
                    errors.append(
                        f"{jlabel}: self-hosted runner forbidden with untrusted triggers {sorted(triggers & UNTRUSTED_TRIGGERS)}: {'; '.join(sh_reasons)}"
                    )
                elif not triggers or not triggers.issubset(TRUSTED_ONLY_TRIGGERS):
                    errors.append(
                        f"{jlabel}: self-hosted runner only permitted on schedule/workflow_dispatch workflows"
                    )
                else:
                    if "github.repository_owner" not in job_if:
                        errors.append(
                            f"{jlabel}: self-hosted job missing github.repository_owner guard in 'if:'"
                        )
                    if "workflow_dispatch" in triggers and "refs/heads/main" not in job_if:
                        errors.append(
                            f"{jlabel}: self-hosted workflow_dispatch job missing refs/heads/main guard in 'if:'"
                        )

            # Check steps
            steps = job_obj.get("steps")
            if isinstance(steps, list):
                for step in steps:
                    if not isinstance(step, dict):
                        continue
                    uses = step.get("uses")
                    if isinstance(uses, str):
                        ref = uses.strip()
                        if ref.startswith("./"):
                            workflow["actions"] += 1
                        elif "@" not in ref:
                            errors.append(f"{jlabel}: action {ref} is missing an immutable ref")
                        else:
                            action, rev = ref.rsplit("@", 1)
                            workflow["actions"] += 1
                            if not SHA_RE.fullmatch(rev):
                                errors.append(
                                    f"{jlabel}: {action} is not pinned to a 40-character SHA"
                                )
                            if action == "actions/checkout":
                                with_cfg = step.get("with")
                                if not isinstance(with_cfg, dict) or str(with_cfg.get("persist-credentials", "")).lower() != "false":
                                    errors.append(
                                        f"{jlabel}: actions/checkout must set persist-credentials: false"
                                    )
                                else:
                                    workflow["checkout_credentials_disabled"] += 1
                    run_cmd = step.get("run")
                    if isinstance(run_cmd, str):
                        if UNSAFE_RUN_EXPR_RE.search(run_cmd):
                            errors.append(
                                f"{jlabel}: unsafe github.event/head_ref interpolation directly in run script"
                            )
                        if SECRET_PRINT_RE.search(run_cmd):
                            errors.append(
                                f"{jlabel}: possible secret or token exposure in shell output"
                            )

    return workflow, errors


def check_workflows_dir(workflow_dir: Path = WORKFLOW_DIR) -> dict[str, Any]:
    errors: list[str] = []
    report: list[dict[str, Any]] = []
    files = sorted((*workflow_dir.glob("*.yml"), *workflow_dir.glob("*.yaml")))
    if not files:
        errors.append("no workflow files found")
    for path in files:
        relative = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
        wf, errs = check_workflow_text(
            relative,
            path.read_text(encoding="utf-8"),
            workflow_dir=workflow_dir,
        )
        report.append(wf)
        errors.extend(errs)
    return {
        "status": "PASS" if not errors else "FAIL",
        "workflows": report,
        "errors": errors,
    }


def main() -> int:
    result = check_workflows_dir(WORKFLOW_DIR)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
