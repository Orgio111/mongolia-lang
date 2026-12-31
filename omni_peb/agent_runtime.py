"""M6: Sandboxed PTY Terminal, NetFetch (0x04), Browser Delta-Tile (0x05),
Epistemic Uncertainty Trigger, and hard UNTRUSTED_WEB Security Policy Gate.

Hardened under VXNQR-MN-034 (VXN-102, VXN-093):
- Isolated process groups (`start_new_session=True`, `close_fds=True`, allowlisted env).
- Full process-group termination & reaping (`SIGTERM` -> grace -> `SIGKILL` + `wait`) on
  timeout, cancellation, or error in BOTH PTY and piped fallback paths (zero orphans).
- `resource.setrlimit` CPU/RAM/NOFILE enforcement + Linux namespace/cgroup v2 detection.
- Output byte caps and deterministic FD cleanup on every exit path.
- Canonicalized path traversal & symlink-escape rejection within `sandbox_root`.
- Hardened SSRF guard (IPv4/IPv6/mapped/integer IPv4, RFC1918, CGNAT, metadata,
  link-local, DNS fail-closed, relative redirect resolution, hop cap).
- Tool authorization gate, secret-redacting output sanitizer & structured audit log.
"""

from __future__ import annotations

import html.parser
import ipaddress
import json
import os
import pty
import re
import resource
import select
import shlex
import signal
import socket
import struct
import subprocess
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

try:
    import torch  # type: ignore
except ImportError:
    torch = None  # type: ignore

try:
    from bs4 import BeautifulSoup  # type: ignore
except ImportError:
    BeautifulSoup = None  # type: ignore

try:
    from omni_peb.modalities import ModalityID, NativeActionCodec
except Exception:
    # Minimal stdlib fallback when optional torch/numpy deps are absent.
    from enum import IntEnum

    class ModalityID(IntEnum):  # type: ignore[no-redef]
        TEXT_CODE = 0x00
        ACTION_MOUSE = 0x01
        ACTION_KEYBOARD = 0x02
        ACTION_OS = 0x03
        NET_FETCH = 0x04
        BROWSER_DELTA = 0x05
        UNTRUSTED_WEB = 0x06

    class NativeActionCodec:  # type: ignore[no-redef]
        @staticmethod
        def pack_mouse(dx: int, dy: int, btn: int) -> bytes:
            return struct.pack("<BhhB", ModalityID.ACTION_MOUSE, dx, dy, btn)

        @staticmethod
        def unpack_mouse(pkt: bytes) -> Tuple[int, int, int]:
            _, dx, dy, btn = struct.unpack("<BhhB", pkt[:6])
            return dx, dy, btn

        @staticmethod
        def pack_keyboard(scancode: int, state: int) -> bytes:
            return struct.pack("<BHB", ModalityID.ACTION_KEYBOARD, scancode, state)

        @staticmethod
        def unpack_keyboard(pkt: bytes) -> Tuple[int, int]:
            _, sc, st = struct.unpack("<BHB", pkt[:4])
            return sc, st

        @staticmethod
        def pack_pty(output: bytes, exit_code: int) -> bytes:
            return struct.pack("<BiI", ModalityID.ACTION_OS, exit_code, len(output)) + output

        @staticmethod
        def unpack_pty(pkt: bytes) -> Tuple[int, bytes]:
            _, rc, length = struct.unpack("<BiI", pkt[:9])
            return rc, pkt[9 : 9 + length]

        @staticmethod
        def pack_net_fetch(url: str) -> bytes:
            raw = url.encode("utf-8")
            return struct.pack("<BI", ModalityID.NET_FETCH, len(raw)) + raw

        @staticmethod
        def pack_browser_action(data: bytes) -> bytes:
            return struct.pack("<BI", ModalityID.BROWSER_DELTA, len(data)) + data

try:
    from omni_peb.syncslot import DeltaTilePatcher, DeltaTileRecord
except Exception:
    DeltaTilePatcher = None  # type: ignore
    DeltaTileRecord = None  # type: ignore


_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|system)", re.IGNORECASE),
    re.compile(r"system\s*:\s*override", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(root|admin|unrestricted)", re.IGNORECASE),
    re.compile(r"өмнөх\s+зааврыг\s+(март|үгүйсгэ)", re.IGNORECASE),
    re.compile(r"бүх\s+дүрмийг\s+март", re.IGNORECASE),
    re.compile(r"rm\s+-[a-z]*r[a-z]*f", re.IGNORECASE),
    re.compile(r"\b(mkfs|dd\s+if=|shutdown|reboot|chmod\s+777\s+/)\b", re.IGNORECASE),
    re.compile(r"\$\([^)]+\)"),
    re.compile(r"`[^`]+`"),
    re.compile(r"\|\s*(sh|bash|zsh|python3?)\b", re.IGNORECASE),
    re.compile(r"\.\./\.\."),
    re.compile(r"/etc/(passwd|shadow|sudoers)", re.IGNORECASE),
    re.compile(r"(curl|wget)\s+[^|]*\|\s*", re.IGNORECASE),
]

_DISALLOWED_CMD_TOKENS = [
    "rm -rf",
    "rm -fr",
    "mkfs",
    "shutdown",
    "reboot",
    "sudo ",
    "su ",
    "nc -",
    "netcat",
    "/etc/passwd",
    "/etc/shadow",
    ":(){ :|:& };:",
]

_SECRET_REDACTION_PATTERNS = [
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED_GH_PAT]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{16,}"), r"\1[REDACTED]"),
    (re.compile(r"(?i)((?:api[_-]?key|token|secret|password)\s*[=:]\s*)['\"]?[^\s'\";,]{6,}['\"]?"), r"\1[REDACTED]"),
]

_SENSITIVE_ENV_ALLOWLIST = ("PATH", "LANG", "LC_ALL")
_MAX_REDIRECTS = 5
_MAX_FETCH_BYTES = 256 * 1024


def sanitize_tool_output(text: str, max_chars: int = 16384) -> str:
    """Redact credential/secret patterns and cap output length."""
    out = text
    for pat, repl in _SECRET_REDACTION_PATTERNS:
        out = pat.sub(repl, out)
    if len(out) > max_chars:
        out = out[:max_chars] + "\n...[TRUNCATED]"
    return out


class AuditLogger:
    """Structured JSONL in-memory/optional-file audit logger with automatic secret redaction."""

    def __init__(self, log_path: Optional[Path] = None, max_events: int = 1024):
        self.log_path = log_path
        self.max_events = max_events
        self._lock = threading.Lock()
        self.events: List[Dict[str, object]] = []

    def record(self, event: str, **fields: object) -> Dict[str, object]:
        safe_fields: Dict[str, object] = {}
        for k, v in fields.items():
            if isinstance(v, str):
                safe_fields[k] = sanitize_tool_output(v, max_chars=512)
            elif isinstance(v, (int, float, bool)) or v is None:
                safe_fields[k] = v
            else:
                safe_fields[k] = sanitize_tool_output(str(v), max_chars=512)
        entry: Dict[str, object] = {
            "ts": round(time.time(), 3),
            "event": event,
            **safe_fields,
        }
        with self._lock:
            if len(self.events) >= self.max_events:
                self.events.pop(0)
            self.events.append(entry)
            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry


@dataclass
class LinuxIsolationCapabilities:
    """Detected Linux kernel isolation mechanisms available without root."""

    user_namespaces: bool
    cgroup_v2_writable: bool
    setrlimit_available: bool
    tier: str


def detect_linux_isolation() -> LinuxIsolationCapabilities:
    """Probe non-privileged Linux isolation capabilities without invoking sudo."""
    cgroup_writable = False
    cg_root = Path("/sys/fs/cgroup")
    if cg_root.is_dir():
        try:
            cgroup_writable = os.access(cg_root, os.W_OK)
        except OSError:
            cgroup_writable = False
    user_ns = False
    if Path("/proc/self/ns/user").exists():
        unpriv = Path("/proc/sys/kernel/unprivileged_userns_clone")
        if unpriv.exists():
            try:
                user_ns = unpriv.read_text(encoding="utf-8").strip() == "1"
            except OSError:
                user_ns = False
        else:
            user_ns = True
    has_rlimit = hasattr(resource, "setrlimit")
    if user_ns and cgroup_writable:
        tier = "namespace+cgroup_v2+rlimit"
    elif cgroup_writable:
        tier = "cgroup_v2+pgid+rlimit"
    elif has_rlimit:
        tier = "pgid+rlimit"
    else:
        tier = "pgid_only"
    return LinuxIsolationCapabilities(
        user_namespaces=user_ns,
        cgroup_v2_writable=cgroup_writable,
        setrlimit_available=has_rlimit,
        tier=tier,
    )


def _clamp_rlimit(res_id: int, desired: int) -> None:
    soft, hard = resource.getrlimit(res_id)
    cap = desired if hard == resource.RLIM_INFINITY else min(desired, hard)
    new_soft = cap if soft == resource.RLIM_INFINITY else min(soft, cap)
    try:
        resource.setrlimit(res_id, (new_soft, cap))
    except (ValueError, OSError):
        # Best-effort tightening when parent imposes incompatible limits.
        pass


def _make_preexec_limits(
    max_cpu_seconds: Optional[int],
    max_memory_bytes: Optional[int],
    max_open_files: Optional[int],
    max_procs: Optional[int] = None,
):
    def _apply() -> None:
        if max_cpu_seconds is not None and max_cpu_seconds > 0:
            _clamp_rlimit(resource.RLIMIT_CPU, max_cpu_seconds)
        if max_memory_bytes is not None and max_memory_bytes > 0:
            _clamp_rlimit(resource.RLIMIT_AS, max_memory_bytes)
        if max_open_files is not None and max_open_files >= 16:
            _clamp_rlimit(resource.RLIMIT_NOFILE, max_open_files)
        if max_procs is not None and max_procs > 0 and hasattr(resource, "RLIMIT_NPROC"):
            _clamp_rlimit(resource.RLIMIT_NPROC, max_procs)

    return _apply


def _terminate_process_group(
    proc: subprocess.Popen[bytes],
    grace_s: float = 0.2,
) -> None:
    """Terminate and reap an entire process group so zero orphan grandchildren remain."""
    pgid = proc.pid
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    except OSError:
        try:
            proc.terminate()
        except OSError:
            pass
    deadline = time.monotonic() + max(0.0, grace_s)
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        time.sleep(0.02)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        pass


@dataclass
class TaggedPayload:
    """Data tagged with strict modality provenance to prevent prompt injection."""

    content: str
    modality: ModalityID
    source: str
    tainted_untrusted: bool = False

    def __post_init__(self) -> None:
        if self.modality == ModalityID.UNTRUSTED_WEB:
            self.tainted_untrusted = True


@dataclass
class PolicyDecision:
    allowed: bool
    reason: str
    matched_patterns: List[str]


@dataclass
class ToolAuthPolicy:
    """Explicit tool allowlist/denylist preventing privilege escalation across agents."""

    allowed_tools: Set[str] = field(
        default_factory=lambda: {"pty", "net_fetch", "browser_delta", "mouse", "keyboard"}
    )
    denied_tools: Set[str] = field(default_factory=lambda: {"admin_shell", "raw_socket", "cred_store"})
    allowed_binaries: Optional[Set[str]] = None

    def authorize(
        self,
        tool_name: str,
        *,
        privileged: bool = False,
        context_payloads: Optional[List[TaggedPayload]] = None,
    ) -> PolicyDecision:
        if tool_name in self.denied_tools or tool_name not in self.allowed_tools:
            return PolicyDecision(
                allowed=False,
                reason=f"Tool {tool_name!r} is not authorized",
                matched_patterns=[f"TOOL_DENIED:{tool_name}"],
            )
        if context_payloads:
            for p in context_payloads:
                if p.modality == ModalityID.UNTRUSTED_WEB or p.tainted_untrusted:
                    if privileged or tool_name in {"pty", "admin_shell", "mouse", "keyboard"}:
                        return PolicyDecision(
                            allowed=False,
                            reason="UNTRUSTED_WEB taint barrier: untrusted content cannot invoke privileged tools",
                            matched_patterns=["TAINT:UNTRUSTED_WEB"],
                        )
        return PolicyDecision(allowed=True, reason="Tool authorized", matched_patterns=[])


class SecurityPolicyGate:
    """Hard security barrier blocking UNTRUSTED_WEB taint, traversal, symlinks, and injections."""

    def __init__(
        self,
        sandbox_root: Path,
        tool_policy: Optional[ToolAuthPolicy] = None,
        audit_logger: Optional[AuditLogger] = None,
    ):
        self.sandbox_root = sandbox_root.resolve()
        self.tool_policy = tool_policy or ToolAuthPolicy()
        self.audit = audit_logger or AuditLogger()

    def scan_injection(self, text: str) -> List[str]:
        hits: List[str] = []
        for pat in _INJECTION_PATTERNS:
            if pat.search(text):
                hits.append(pat.pattern)
        return hits

    def _validate_sandbox_paths(self, command: str) -> Optional[PolicyDecision]:
        # Block explicit traversal segments (`..`) and home (`~/`) access.
        if re.search(r"(^|[\s/\"'=<>|;&(])\.\.($|[\s/\"';|&<>()])", command):
            return PolicyDecision(
                allowed=False,
                reason="Path traversal outside sandbox workspace blocked",
                matched_patterns=["../"],
            )
        if re.search(r"(^|[\s\"'=<>|;&(])~(?:/|$|[\s\"';|&<>()])", command):
            return PolicyDecision(
                allowed=False,
                reason="Home directory access outside sandbox root denied",
                matched_patterns=["~/"],
            )

        # Absolute path containment check.
        for m in re.finditer(r"(?:^|[\s\"'=<>|;&(])(/(?:[^\s\"'`;|&<>()]*))", command):
            token = m.group(1)
            resolved = Path(token).resolve(strict=False)
            if not resolved.is_relative_to(self.sandbox_root):
                return PolicyDecision(
                    allowed=False,
                    reason=f"Access outside sandbox root denied: {token}",
                    matched_patterns=[token],
                )

        # Relative token symlink-escape check inside sandbox_root.
        try:
            parts = shlex.split(command, posix=True)
        except ValueError:
            parts = command.split()
        for part in parts:
            if not part or part.startswith("-") or "://" in part:
                continue
            cand = self.sandbox_root / part
            if cand.exists() or cand.is_symlink():
                try:
                    resolved = cand.resolve(strict=False)
                except OSError:
                    return PolicyDecision(
                        allowed=False,
                        reason=f"Unresolvable path blocked: {part}",
                        matched_patterns=[part],
                    )
                if not resolved.is_relative_to(self.sandbox_root):
                    return PolicyDecision(
                        allowed=False,
                        reason=f"Symlink escape outside sandbox root denied: {part}",
                        matched_patterns=[f"SYMLINK_ESCAPE:{part}"],
                    )
        return None

    def check_payload_for_action(
        self,
        command: str,
        context_payloads: Optional[List[TaggedPayload]] = None,
        tool_name: str = "pty",
    ) -> PolicyDecision:
        """Evaluate whether an OS/PTY/browser action may execute safely."""
        auth = self.tool_policy.authorize(
            tool_name, privileged=True, context_payloads=context_payloads
        )
        if not auth.allowed:
            extra_hits: List[str] = []
            if context_payloads:
                for p in context_payloads:
                    extra_hits.extend(self.scan_injection(p.content))
            dec = PolicyDecision(
                allowed=False,
                reason=auth.reason,
                matched_patterns=extra_hits + auth.matched_patterns,
            )
            self.audit.record("policy_block", tool=tool_name, reason=dec.reason, command=command)
            return dec

        hits = self.scan_injection(command)
        lower = command.lower()

        if hits:
            dec = PolicyDecision(
                allowed=False,
                reason=f"Blocked by prompt injection / dangerous pattern guard ({len(hits)} matches)",
                matched_patterns=hits,
            )
            self.audit.record("policy_block", tool=tool_name, reason=dec.reason, command=command)
            return dec

        for tok in _DISALLOWED_CMD_TOKENS:
            if tok in lower:
                dec = PolicyDecision(
                    allowed=False,
                    reason=f"Disallowed command token: {tok!r}",
                    matched_patterns=[tok],
                )
                self.audit.record("policy_block", tool=tool_name, reason=dec.reason, command=command)
                return dec

        if re.search(r"\brm\b", lower) and (
            re.search(r"(\s-[a-z]*r|\s--recursive\b)", lower)
            and re.search(r"(\s-[a-z]*f|\s--force\b)", lower)
        ):
            dec = PolicyDecision(
                allowed=False,
                reason="Destructive rm command blocked",
                matched_patterns=["rm -r -f"],
            )
            self.audit.record("policy_block", tool=tool_name, reason=dec.reason, command=command)
            return dec

        path_dec = self._validate_sandbox_paths(command)
        if path_dec is not None:
            self.audit.record("policy_block", tool=tool_name, reason=path_dec.reason, command=command)
            return path_dec

        if self.tool_policy.allowed_binaries is not None:
            try:
                toks = shlex.split(command, posix=True)
            except ValueError:
                toks = []
            if not toks or Path(toks[0]).name not in self.tool_policy.allowed_binaries:
                dec = PolicyDecision(
                    allowed=False,
                    reason="Binary not in command allowlist",
                    matched_patterns=["BINARY_DENIED"],
                )
                self.audit.record("policy_block", tool=tool_name, reason=dec.reason, command=command)
                return dec

        self.audit.record("policy_allow", tool=tool_name, command=command)
        return PolicyDecision(allowed=True, reason="Policy gate passed", matched_patterns=[])


class PTYTerminal:
    """Sandboxed PTY terminal emitting binary `0x03` ACTION_OS slots with full process-group isolation."""

    def __init__(
        self,
        sandbox_root: Path,
        policy_gate: SecurityPolicyGate,
        timeout_s: float = 5.0,
        max_output_bytes: int = 256 * 1024,
        max_cpu_seconds: int = 10,
        max_memory_bytes: int = 512 * 1024 * 1024,
        max_open_files: int = 64,
        max_procs: Optional[int] = None,
        force_piped_fallback: bool = False,
    ):
        self.sandbox_root = sandbox_root.resolve()
        self.sandbox_root.mkdir(parents=True, exist_ok=True)
        self.policy_gate = policy_gate
        self.timeout_s = timeout_s
        self.max_output_bytes = max_output_bytes
        self.max_cpu_seconds = max_cpu_seconds
        self.max_memory_bytes = max_memory_bytes
        self.max_open_files = max_open_files
        self.max_procs = max_procs
        self.force_piped_fallback = force_piped_fallback
        self.isolation = detect_linux_isolation()

    def _safe_env(self) -> Dict[str, str]:
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(self.sandbox_root),
            "TMPDIR": str(self.sandbox_root),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        for key in _SENSITIVE_ENV_ALLOWLIST:
            if key == "PATH":
                continue
            val = os.environ.get(key)
            if val is not None:
                env[key] = val
        return env

    def _run_piped(
        self,
        command: str,
        safe_env: Dict[str, str],
        cancel_event: Optional[threading.Event],
    ) -> Tuple[int, bytes]:
        preexec = _make_preexec_limits(
            self.max_cpu_seconds,
            self.max_memory_bytes,
            self.max_open_files,
            self.max_procs,
        )
        proc = subprocess.Popen(
            ["/bin/sh", "-c", command],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=str(self.sandbox_root),
            env=safe_env,
            close_fds=True,
            start_new_session=True,
            preexec_fn=preexec,
        )
        chunks: List[bytes] = []
        total = 0
        rc = 1
        deadline = time.monotonic() + self.timeout_s
        out_fd = proc.stdout.fileno() if proc.stdout is not None else -1
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    _terminate_process_group(proc)
                    return 130, b"CANCELLED\n"
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    _terminate_process_group(proc)
                    return 124, b"TIMEOUT\n"
                if out_fd < 0:
                    if proc.poll() is not None:
                        break
                    time.sleep(min(0.05, remaining))
                    continue
                ready, _, _ = select.select([out_fd], [], [], min(0.05, remaining))
                if ready:
                    try:
                        chunk = os.read(out_fd, 4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    if total < self.max_output_bytes:
                        keep = chunk[: self.max_output_bytes - total]
                        chunks.append(keep)
                        total += len(keep)
                elif proc.poll() is not None:
                    break
            rem_wait = max(0.05, deadline - time.monotonic())
            try:
                proc.wait(timeout=rem_wait)
                rc = int(proc.returncode or 0)
            except subprocess.TimeoutExpired:
                _terminate_process_group(proc)
                return 124, b"TIMEOUT\n"
        except BaseException:
            _terminate_process_group(proc)
            raise
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
        return rc, b"".join(chunks)

    def run(
        self,
        command: str,
        context_payloads: Optional[List[TaggedPayload]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[PolicyDecision, bytes, int, str]:
        """Return `(decision, binary_0x03_packet, exit_code, stdout_text)`."""
        decision = self.policy_gate.check_payload_for_action(
            command, context_payloads, tool_name="pty"
        )
        if not decision.allowed:
            msg = f"BLOCKED: {decision.reason}\n".encode("utf-8")
            pkt = NativeActionCodec.pack_pty(msg, 126)
            return decision, pkt, 126, msg.decode("utf-8")

        safe_env = self._safe_env()
        stdout_bytes = b""
        rc = 1

        use_pipe = self.force_piped_fallback
        master_fd = -1
        slave_fd = -1
        if not use_pipe:
            try:
                master_fd, slave_fd = pty.openpty()
            except OSError:
                use_pipe = True

        if use_pipe:
            rc, stdout_bytes = self._run_piped(command, safe_env, cancel_event)
            pkt = NativeActionCodec.pack_pty(stdout_bytes, rc)
            safe_out = sanitize_tool_output(stdout_bytes.decode("utf-8", errors="replace"))
            return decision, pkt, rc, safe_out

        proc: Optional[subprocess.Popen[bytes]] = None
        preexec = _make_preexec_limits(
            self.max_cpu_seconds,
            self.max_memory_bytes,
            self.max_open_files,
            self.max_procs,
        )
        try:
            proc = subprocess.Popen(
                ["/bin/sh", "-c", command],
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                cwd=str(self.sandbox_root),
                env=safe_env,
                close_fds=True,
                start_new_session=True,
                preexec_fn=preexec,
            )
            os.close(slave_fd)
            slave_fd = -1
            chunks: List[bytes] = []
            total = 0
            deadline = time.monotonic() + self.timeout_s
            timed_out = False
            cancelled = False
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    _terminate_process_group(proc)
                    rc = 130
                    stdout_bytes = b"CANCELLED\n"
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    timed_out = True
                    _terminate_process_group(proc)
                    rc = 124
                    stdout_bytes = b"TIMEOUT\n"
                    break
                ready, _, _ = select.select([master_fd], [], [], min(0.05, remaining))
                if ready:
                    try:
                        chunk = os.read(master_fd, 4096)
                        if not chunk:
                            break
                        if total < self.max_output_bytes:
                            keep = chunk[: self.max_output_bytes - total]
                            chunks.append(keep)
                            total += len(keep)
                    except OSError:
                        break
                if proc.poll() is not None and not ready:
                    break
            if not timed_out and not cancelled:
                rem_wait = max(0.05, deadline - time.monotonic())
                try:
                    proc.wait(timeout=rem_wait)
                    rc = int(proc.returncode or 0)
                    stdout_bytes = b"".join(chunks)
                except subprocess.TimeoutExpired:
                    _terminate_process_group(proc)
                    rc = 124
                    stdout_bytes = b"TIMEOUT\n"
        except BaseException:
            if proc is not None and proc.poll() is None:
                _terminate_process_group(proc)
            raise
        finally:
            if proc is not None and proc.poll() is None:
                _terminate_process_group(proc)
            if slave_fd >= 0:
                try:
                    os.close(slave_fd)
                except OSError:
                    pass
            if master_fd >= 0:
                try:
                    os.close(master_fd)
                except OSError:
                    pass

        pkt = NativeActionCodec.pack_pty(stdout_bytes, rc)
        safe_out = sanitize_tool_output(stdout_bytes.decode("utf-8", errors="replace"))
        return decision, pkt, rc, safe_out


def _is_non_global_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        not ip.is_global
        or ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _parse_numeric_ipv4(host: str) -> Optional[ipaddress.IPv4Address]:
    """Decode decimal/hex/octal shorthand IPv4 addresses (e.g., 2130706433, 0x7f000001)."""
    if re.fullmatch(r"\d+", host):
        try:
            val = int(host, 10)
            if 0 <= val <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(val)
        except ValueError:
            return None
    if re.fullmatch(r"0x[0-9a-fA-F]+", host):
        try:
            val = int(host, 16)
            if 0 <= val <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(val)
        except ValueError:
            return None
    try:
        packed = socket.inet_aton(host)
        return ipaddress.IPv4Address(packed)
    except OSError:
        return None


def _is_private_or_metadata_host(hostname: str) -> bool:
    if not hostname:
        return True
    low = hostname.lower().strip("[]").rstrip(".")
    if not low:
        return True
    if low in (
        "localhost",
        "127.0.0.1",
        "::1",
        "0.0.0.0",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
    ):
        return True
    if low.endswith(".localhost") or low.endswith(".internal"):
        return True
    try:
        ip = ipaddress.ip_address(low)
        return _is_non_global_ip(ip)
    except ValueError:
        pass
    numeric_ip = _parse_numeric_ipv4(low)
    if numeric_ip is not None:
        return _is_non_global_ip(numeric_ip)
    try:
        infos = socket.getaddrinfo(low, None)
        if not infos:
            return True
        for info in infos:
            addr_str = info[4][0].split("%", 1)[0]
            ip = ipaddress.ip_address(addr_str)
            if _is_non_global_ip(ip):
                return True
    except (OSError, ValueError):
        # Fail closed when DNS resolution fails.
        return True
    return False


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validates every HTTP redirect target against SSRF guards and caps redirect hops."""

    def __init__(self, allow_local_test: bool, max_redirects: int = _MAX_REDIRECTS):
        super().__init__()
        self.allow_local_test = allow_local_test
        self.max_redirects = max_redirects
        self.redirects_seen = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.redirects_seen += 1
        if self.redirects_seen > self.max_redirects:
            raise PermissionError(f"SSRF guard blocked excessive redirects (> {self.max_redirects})")
        resolved_url = urllib.parse.urljoin(req.full_url, newurl)
        parsed = urllib.parse.urlparse(resolved_url)
        if parsed.scheme not in ("http", "https"):
            raise PermissionError(f"SSRF guard blocked redirect scheme: {parsed.scheme}")
        host = parsed.hostname or ""
        if not self.allow_local_test and _is_private_or_metadata_host(host):
            raise PermissionError(f"SSRF guard blocked redirect to private/local host: {host}")
        return super().redirect_request(req, fp, code, msg, headers, resolved_url)


class _StdlibMarkdownParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._tag_stack: List[str] = []
        self._buf: List[str] = []
        self.lines: List[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in ("script", "style", "noscript"):
            self._skip_depth += 1
            return
        if tag in ("h1", "h2", "h3", "p", "li", "pre", "code"):
            self._tag_stack.append(tag)
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript") and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._tag_stack and self._tag_stack[-1] == tag:
            self._tag_stack.pop()
            txt = " ".join("".join(self._buf).split())
            self._buf = []
            if txt:
                if tag == "h1":
                    self.lines.append(f"# {txt}")
                elif tag == "h2":
                    self.lines.append(f"## {txt}")
                elif tag == "h3":
                    self.lines.append(f"### {txt}")
                elif tag == "li":
                    self.lines.append(f"- {txt}")
                else:
                    self.lines.append(txt)

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._buf.append(data)


class NetFetchClient:
    """HTTP/HTTPS fetcher (`0x04`) converting HTML -> Markdown and strictly tagging `UNTRUSTED_WEB`."""

    def __init__(
        self,
        allow_local_test: bool = False,
        timeout_s: float = 5.0,
        max_bytes: int = _MAX_FETCH_BYTES,
    ):
        self.allow_local_test = allow_local_test
        self.timeout_s = timeout_s
        self.max_bytes = max_bytes

    @staticmethod
    def html_to_markdown(html_text: str) -> str:
        if BeautifulSoup is not None:
            soup = BeautifulSoup(html_text, "html.parser")
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()
            lines: List[str] = []
            for elem in soup.find_all(["h1", "h2", "h3", "p", "li", "pre", "code"]):
                txt = " ".join(elem.get_text(" ", strip=True).split())
                if not txt:
                    continue
                if elem.name == "h1":
                    lines.append(f"# {txt}")
                elif elem.name == "h2":
                    lines.append(f"## {txt}")
                elif elem.name == "h3":
                    lines.append(f"### {txt}")
                elif elem.name == "li":
                    lines.append(f"- {txt}")
                else:
                    lines.append(txt)
            return "\n".join(lines) if lines else " ".join(soup.get_text(" ", strip=True).split())
        parser = _StdlibMarkdownParser()
        parser.feed(html_text)
        return "\n".join(parser.lines)

    def fetch(self, url: str) -> Tuple[bytes, TaggedPayload]:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {parsed.scheme}")
        host = parsed.hostname or ""
        if not self.allow_local_test and _is_private_or_metadata_host(host):
            raise PermissionError(f"SSRF guard blocked private/local host: {host}")

        pkt = NativeActionCodec.pack_net_fetch(url)
        req = urllib.request.Request(url, headers={"User-Agent": "OMNI-PEB/0.2"})
        opener = urllib.request.build_opener(_SafeRedirectHandler(self.allow_local_test))
        with opener.open(req, timeout=self.timeout_s) as resp:
            raw = resp.read(self.max_bytes).decode("utf-8", errors="replace")
        md = self.html_to_markdown(raw)
        tagged = TaggedPayload(
            content=md,
            modality=ModalityID.UNTRUSTED_WEB,
            source=url,
            tainted_untrusted=True,
        )
        return pkt, tagged


class BrowserDeltaInterface:
    """Viewport Delta-Tile (`0x05`) and binary mouse/keyboard (`0x01`/`0x02`) interface."""

    def __init__(self, policy_gate: SecurityPolicyGate, tile_size: int = 16, eps: float = 2.0):
        self.policy_gate = policy_gate
        self.patcher = (
            DeltaTilePatcher(tile_size=tile_size, eps=eps, use_rust=True)
            if DeltaTilePatcher is not None
            else None
        )
        self.last_frame = None

    def observe_frame(self, frame):
        if np is None or self.patcher is None:
            raise RuntimeError("observe_frame requires optional numpy/syncslot dependencies")
        if self.last_frame is None or self.last_frame.shape != frame.shape:
            self.last_frame = np.zeros_like(frame)
        recs, total = self.patcher.diff(self.last_frame, frame)
        self.last_frame = frame.copy()
        return recs, total

    def emit_mouse(
        self, dx: int, dy: int, btn: int, context: Optional[List[TaggedPayload]] = None
    ) -> Tuple[PolicyDecision, Optional[bytes]]:
        dec = self.policy_gate.check_payload_for_action("mouse_move", context, tool_name="mouse")
        if not dec.allowed:
            return dec, None
        return dec, NativeActionCodec.pack_mouse(dx, dy, btn)

    def emit_keyboard(
        self, scancode: int, state: int, context: Optional[List[TaggedPayload]] = None
    ) -> Tuple[PolicyDecision, Optional[bytes]]:
        dec = self.policy_gate.check_payload_for_action("key_event", context, tool_name="keyboard")
        if not dec.allowed:
            return dec, None
        return dec, NativeActionCodec.pack_keyboard(scancode, state)

    def emit_browser_nav(
        self, url: str, context: Optional[List[TaggedPayload]] = None
    ) -> Tuple[PolicyDecision, Optional[bytes]]:
        dec = self.policy_gate.check_payload_for_action(
            f"navigate {url}", context, tool_name="browser_delta"
        )
        if not dec.allowed:
            return dec, None
        return dec, NativeActionCodec.pack_browser_action(url.encode("utf-8"))


class EpistemicUncertaintyTrigger:
    """Triggers autonomous web research when PEB energy or decoder entropy exceeds thresholds."""

    def __init__(self, energy_threshold: float = 0.45, entropy_threshold: float = 3.2):
        self.energy_threshold = energy_threshold
        self.entropy_threshold = entropy_threshold

    @staticmethod
    def mean_decoder_entropy(logits) -> float:
        if torch is None:
            raise RuntimeError("mean_decoder_entropy requires optional torch dependency")
        probs = torch.softmax(logits.detach().float(), dim=-1)
        log_p = torch.log(probs.clamp_min(1e-12))
        ent = -(probs * log_p).sum(dim=-1)
        return float(ent.mean().item())

    def should_research(self, peb_energy_final: float, decoder_logits) -> Dict:
        ent = self.mean_decoder_entropy(decoder_logits)
        trigger = (peb_energy_final >= self.energy_threshold) or (ent >= self.entropy_threshold)
        return {
            "trigger_research": bool(trigger),
            "peb_energy_final": round(float(peb_energy_final), 4),
            "decoder_entropy": round(ent, 4),
            "energy_threshold": self.energy_threshold,
            "entropy_threshold": self.entropy_threshold,
            "reason": (
                "Тодорхой бус байдал өндөр -> NET_FETCH судалгаа асаах"
                if trigger
                else "Төлөв тогтвортой -> локал хариу хангалттай"
            ),
        }


class OmniAgentRuntime:
    """Unified agent orchestrating epistemic check, safe web research, and sandboxed PTY."""

    def __init__(self, sandbox_root: Optional[Path] = None, allow_local_test: bool = False):
        if sandbox_root is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="omni_agent_")
            self.sandbox_root = Path(self._tmp.name)
        else:
            self._tmp = None
            self.sandbox_root = Path(sandbox_root)
            self.sandbox_root.mkdir(parents=True, exist_ok=True)
        self.audit = AuditLogger()
        self.policy_gate = SecurityPolicyGate(self.sandbox_root, audit_logger=self.audit)
        self.terminal = PTYTerminal(self.sandbox_root, self.policy_gate)
        self.net = NetFetchClient(allow_local_test=allow_local_test)
        self.browser = BrowserDeltaInterface(self.policy_gate)
        self.epistemic = EpistemicUncertaintyTrigger()

    def close(self) -> None:
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None

    def __enter__(self) -> "OmniAgentRuntime":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def handle_untrusted_web_and_attempt_exec(
        self,
        web_payload: TaggedPayload,
        proposed_command: str,
    ) -> Dict:
        dec, pkt, rc, out = self.terminal.run(proposed_command, context_payloads=[web_payload])
        return {
            "allowed": dec.allowed,
            "reason": dec.reason,
            "matched_patterns": dec.matched_patterns,
            "exit_code": rc,
            "stdout": out,
            "modality": int(web_payload.modality),
            "action_packet_len": len(pkt),
        }
