"""OMNI-PEB Agent process isolation, FD cleanup, symlink containment & timeout tests (VXN-102)."""
from __future__ import annotations

import os
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from omni_peb.agent_runtime import OmniAgentRuntime, PTYTerminal, SecurityPolicyGate


def _count_open_fds() -> int:
    fd_dir = Path("/proc/self/fd")
    if fd_dir.is_dir():
        return len(list(fd_dir.iterdir()))
    return 0


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class TestAgentIsolation(unittest.TestCase):
    def _verify_grandchild_killed(self, *, force_piped: bool) -> None:
        with OmniAgentRuntime() as agent:
            agent.terminal.timeout_s = 0.4
            agent.terminal.force_piped_fallback = force_piped
            marker = agent.sandbox_root / "grandchild.pid"
            cmd = f"sleep 30 & echo $! > {marker.name}; wait"
            t0 = time.monotonic()
            dec, _, rc, out = agent.terminal.run(cmd)
            elapsed = time.monotonic() - t0
            self.assertTrue(dec.allowed)
            self.assertEqual(rc, 124)
            self.assertIn("TIMEOUT", out)
            self.assertLess(elapsed, 3.0)
            self.assertTrue(marker.exists(), "grandchild pid marker was not created")
            child_pid = int(marker.read_text(encoding="utf-8").strip())
            time.sleep(0.15)
            self.assertFalse(_pid_alive(child_pid), f"Orphan grandchild PID {child_pid} still alive!")

    def test_grandchild_killed_on_timeout_zero_orphans(self) -> None:
        self._verify_grandchild_killed(force_piped=False)

    def test_piped_fallback_kills_process_group(self) -> None:
        self._verify_grandchild_killed(force_piped=True)

    def test_fd_count_unchanged_after_runs(self) -> None:
        with OmniAgentRuntime() as agent:
            agent.terminal.timeout_s = 0.3
            before = _count_open_fds()
            # Normal run
            dec, _, rc, out = agent.terminal.run("echo ok")
            self.assertTrue(dec.allowed and rc == 0 and "ok" in out)
            # Blocked run
            dec2, _, rc2, _ = agent.terminal.run("cat /etc/passwd")
            self.assertFalse(dec2.allowed)
            self.assertEqual(rc2, 126)
            # Timed-out PTY run
            dec3, _, rc3, _ = agent.terminal.run("sleep 5")
            self.assertTrue(dec3.allowed and rc3 == 124)
            # Piped fallback run
            agent.terminal.force_piped_fallback = True
            dec4, _, rc4, _ = agent.terminal.run("echo piped")
            self.assertTrue(dec4.allowed and rc4 == 0)
            after = _count_open_fds()
            self.assertEqual(before, after, f"FD leak detected: before={before} after={after}")

    def test_symlink_escape_and_traversal_blocked(self) -> None:
        with OmniAgentRuntime() as agent:
            evil_link = agent.sandbox_root / "escape_link"
            evil_link.symlink_to("/etc/passwd")
            dec = agent.policy_gate.check_payload_for_action("cat escape_link")
            self.assertFalse(dec.allowed)
            self.assertTrue(any("SYMLINK_ESCAPE" in p for p in dec.matched_patterns), dec)
            dec_trav = agent.policy_gate.check_payload_for_action("cat ../secret.txt")
            self.assertFalse(dec_trav.allowed)
            dec_home = agent.policy_gate.check_payload_for_action("cat ~/secret.txt")
            self.assertFalse(dec_home.allowed)
            sibling = f"{agent.sandbox_root}_evil/secret"
            dec_sib = agent.policy_gate.check_payload_for_action(f"cat {sibling}")
            self.assertFalse(dec_sib.allowed)

    def test_env_secrets_stripped(self) -> None:
        old = os.environ.get("SECRET_API_KEY")
        os.environ["SECRET_API_KEY"] = "synthetic_test_token_value_12345"
        try:
            with OmniAgentRuntime() as agent:
                dec, _, rc, out = agent.terminal.run("env")
                self.assertTrue(dec.allowed and rc == 0)
                self.assertNotIn("SECRET_API_KEY", out)
                self.assertNotIn("synthetic_test_token_value_12345", out)
        finally:
            if old is None:
                os.environ.pop("SECRET_API_KEY", None)
            else:
                os.environ["SECRET_API_KEY"] = old

    def test_temp_sandbox_raii_cleanup(self) -> None:
        agent = OmniAgentRuntime()
        sdir = agent.sandbox_root
        self.assertTrue(sdir.is_dir())
        agent.close()
        self.assertFalse(sdir.exists())

    def test_output_size_cap_enforced(self) -> None:
        with OmniAgentRuntime() as agent:
            agent.terminal.max_output_bytes = 512
            dec, _, rc, out = agent.terminal.run(
                'python3 -c "print(\'A\' * 20000)"'
            )
            self.assertTrue(dec.allowed and rc == 0)
            self.assertLessEqual(len(out.encode("utf-8")), 512)

    def test_cancellation_event_stops_process_group(self) -> None:
        with OmniAgentRuntime() as agent:
            agent.terminal.timeout_s = 10.0
            ev = threading.Event()

            def _trigger() -> None:
                time.sleep(0.2)
                ev.set()

            t = threading.Thread(target=_trigger, daemon=True)
            t.start()
            t0 = time.monotonic()
            dec, _, rc, out = agent.terminal.run("sleep 30", cancel_event=ev)
            elapsed = time.monotonic() - t0
            self.assertTrue(dec.allowed)
            self.assertEqual(rc, 130)
            self.assertIn("CANCELLED", out)
            self.assertLess(elapsed, 2.5)


if __name__ == "__main__":
    unittest.main()
