#!/usr/bin/env python3
"""Check GitHub Actions workflows for immutable actions and basic least privilege."""
from pathlib import Path
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = ROOT / ".github" / "workflows"
SHA = re.compile(r"^[0-9a-fA-F]{40}$")
USES = re.compile(r"^\s*-\s*uses:\s*(\S+)")


def main() -> int:
    errors = []
    files = sorted((*WORKFLOW_DIR.glob("*.yml"), *WORKFLOW_DIR.glob("*.yaml")))
    if not files:
        errors.append("no workflow files found")

    report = []
    for path in files:
        lines = path.read_text(encoding="utf-8").splitlines()
        text = "\n".join(lines)
        relative = path.relative_to(ROOT).as_posix()
        workflow = {"file": relative, "actions": 0, "checkout_credentials_disabled": 0}

        if not re.search(r"(?m)^permissions:\s*$", text):
            errors.append(f"{relative}: missing top-level permissions")
        if re.search(r"(?m)^\s*pull_request_target\s*:", text):
            errors.append(f"{relative}: pull_request_target is not permitted")

        for index, line in enumerate(lines):
            match = USES.match(line)
            if not match:
                continue
            reference = match.group(1)
            if "@" not in reference:
                errors.append(f"{relative}:{index + 1}: action is missing an immutable ref")
                continue
            action, revision = reference.rsplit("@", 1)
            workflow["actions"] += 1
            if not SHA.fullmatch(revision):
                errors.append(f"{relative}:{index + 1}: {action} is not pinned to a 40-character SHA")
            if action == "actions/checkout":
                block = lines[index + 1:index + 12]
                if not any(re.search(r"^\s*persist-credentials:\s*false\s*(?:#.*)?$", item) for item in block):
                    errors.append(f"{relative}:{index + 1}: checkout must disable persisted credentials")
                else:
                    workflow["checkout_credentials_disabled"] += 1

        for index, line in enumerate(lines):
            if re.search(r"(?i)\b(?:echo|printf|cat)\b.*(?:secrets\.|github\.token)", line):
                errors.append(f"{relative}:{index + 1}: possible secret or token exposure in shell output")

        report.append(workflow)

    result = {"status": "PASS" if not errors else "FAIL", "workflows": report, "errors": errors}
    print(json.dumps(result, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
