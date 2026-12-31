"""Regression tests for scripts/security/check_workflows.py (VXN-106)."""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCANNER_PATH = ROOT / "scripts" / "security" / "check_workflows.py"

spec = importlib.util.spec_from_file_location("check_workflows", SCANNER_PATH)
assert spec and spec.loader
cw = importlib.util.module_from_spec(spec)
sys.modules["check_workflows"] = cw
spec.loader.exec_module(cw)

PIN = "11d5960a326750d5838078e36cf38b85af677262"


class TestWorkflowScanner(unittest.TestCase):
    def test_pr_rejects_self_hosted(self) -> None:
        wf = f"""
name: BadPR
on:
  pull_request:
permissions:
  contents: read
jobs:
  build:
    runs-on: [self-hosted, Linux, X64]
    steps:
      - uses: actions/checkout@{PIN}
        with:
          persist-credentials: false
"""
        _, errors = cw.check_workflow_text("bad_pr.yml", wf)
        self.assertTrue(any("self-hosted" in e for e in errors), errors)

    def test_matrix_rejects_self_hosted(self) -> None:
        wf = f"""
name: BadMatrix
on:
  pull_request:
permissions:
  contents: read
jobs:
  test:
    strategy:
      matrix:
        include:
          - os: ubuntu-latest
          - os: [self-hosted, Linux, X64]
    runs-on: ${{{{ matrix.os }}}}
    steps:
      - uses: actions/checkout@{PIN}
        with:
          persist-credentials: false
"""
        _, errors = cw.check_workflow_text("bad_matrix.yml", wf)
        self.assertTrue(any("matrix" in e and "self-hosted" in e for e in errors), errors)

    def test_trusted_schedule_runner_allowed(self) -> None:
        wf = f"""
name: TrustedSchedule
on:
  schedule:
    - cron: '0 4 * * 1'
  workflow_dispatch:
permissions:
  contents: read
jobs:
  qualify:
    if: github.repository_owner == 'Orgio111' && (github.event_name == 'schedule' || (github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main'))
    runs-on: [self-hosted, Linux, X64]
    permissions:
      contents: read
    steps:
      - uses: actions/checkout@{PIN}
        with:
          persist-credentials: false
"""
        _, errors = cw.check_workflow_text("trusted.yml", wf)
        self.assertEqual(errors, [], errors)

    def test_reusable_workflow_policy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "bad_callee.yml").write_text(
                f"""
name: Callee
on:
  workflow_call:
permissions:
  contents: read
jobs:
  run_sh:
    runs-on: self-hosted
    steps:
      - uses: actions/checkout@{PIN}
        with:
          persist-credentials: false
""",
                encoding="utf-8",
            )
            caller_inherit = """
name: Caller
on:
  pull_request:
permissions:
  contents: read
jobs:
  call:
    uses: ./.github/workflows/bad_callee.yml
    secrets: inherit
"""
            _, errors = cw.check_workflow_text("caller.yml", caller_inherit, workflow_dir=d)
            self.assertTrue(any("secrets: inherit" in e for e in errors), errors)
            self.assertTrue(any("self-hosted" in e for e in errors), errors)

            remote_unpinned = """
name: RemoteUnpinned
on:
  push:
permissions:
  contents: read
jobs:
  call:
    uses: octo/repo/.github/workflows/ci.yml@main
"""
            _, r_errors = cw.check_workflow_text("remote.yml", remote_unpinned, workflow_dir=d)
            self.assertTrue(any("40-char SHA" in e for e in r_errors), r_errors)

    def test_pull_request_target_policy(self) -> None:
        wf = f"""
name: PRT
on:
  pull_request_target:
permissions:
  contents: read
jobs:
  j:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@{PIN}
        with:
          persist-credentials: false
"""
        _, errors = cw.check_workflow_text("prt.yml", wf)
        self.assertTrue(any("pull_request_target" in e for e in errors), errors)

    def test_write_permissions_rejected(self) -> None:
        wf_all = f"""
name: WriteAll
on:
  pull_request:
permissions: write-all
jobs:
  j:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@{PIN}
        with:
          persist-credentials: false
"""
        _, errors_all = cw.check_workflow_text("write_all.yml", wf_all)
        self.assertTrue(any("write-all" in e for e in errors_all), errors_all)

        wf_pr_write = f"""
name: PrWrite
on:
  pull_request:
permissions:
  contents: write
jobs:
  j:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@{PIN}
        with:
          persist-credentials: false
"""
        _, errors_pr = cw.check_workflow_text("pr_write.yml", wf_pr_write)
        self.assertTrue(any("contents: write" in e for e in errors_pr), errors_pr)

    def test_unpinned_action_rejected(self) -> None:
        wf = """
name: Unpinned
on:
  push:
permissions:
  contents: read
jobs:
  j:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@v4
        with:
          persist-credentials: false
"""
        _, errors = cw.check_workflow_text("unpinned.yml", wf)
        self.assertTrue(any("40-character SHA" in e for e in errors), errors)

    def test_real_repo_workflows_pass(self) -> None:
        res = cw.check_workflows_dir(ROOT / ".github" / "workflows")
        self.assertEqual(res["status"], "PASS", res["errors"])
        self.assertEqual(res["errors"], [], res["errors"])


if __name__ == "__main__":
    unittest.main()
