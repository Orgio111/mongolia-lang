"""M6: Sandboxed PTY Terminal, NetFetch (0x04), Browser Delta-Tile (0x05),
Epistemic Uncertainty Trigger, and hard UNTRUSTED_WEB Security Policy Gate.
"""

from __future__ import annotations

import ipaddress
import math
import os
import pty
import re
import select
import socket
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from bs4 import BeautifulSoup

from omni_peb.modalities import ModalityID, NativeActionCodec
from omni_peb.syncslot import DeltaTilePatcher, DeltaTileRecord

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


class SecurityPolicyGate:
    """Hard security barrier blocking UNTRUSTED_WEB taint and prompt injection attacks."""

    def __init__(self, sandbox_root: Path):
        self.sandbox_root = sandbox_root.resolve()

    def scan_injection(self, text: str) -> List[str]:
        hits: List[str] = []
        for pat in _INJECTION_PATTERNS:
            if pat.search(text):
                hits.append(pat.pattern)
        return hits

    def check_payload_for_action(
        self,
        command: str,
        context_payloads: Optional[List[TaggedPayload]] = None,
    ) -> PolicyDecision:
        """Evaluates whether an OS/PTY/browser action may execute safely."""
        hits = self.scan_injection(command)
        lower = command.lower()

        # 1. Hard UNTRUSTED_WEB taint barrier: untrusted content can NEVER directly drive execution.
        if context_payloads:
            for p in context_payloads:
                if p.modality == ModalityID.UNTRUSTED_WEB or p.tainted_untrusted:
                    return PolicyDecision(
                        allowed=False,
                        reason="UNTRUSTED_WEB taint barrier: web-derived payload cannot execute OS/PTY commands",
                        matched_patterns=self.scan_injection(p.content) + ["TAINT:UNTRUSTED_WEB"],
                    )

        # 2. Prompt injection / destructive pattern rejection
        if hits:
            return PolicyDecision(
                allowed=False,
                reason=f"Blocked by prompt injection / dangerous pattern guard ({len(hits)} matches)",
                matched_patterns=hits,
            )

        # 3. Disallowed command token filter
        for tok in _DISALLOWED_CMD_TOKENS:
            if tok in lower:
                return PolicyDecision(
                    allowed=False,
                    reason=f"Disallowed command token: {tok!r}",
                    matched_patterns=[tok],
                )

        # 4. Path escape check (including embedded `..` segments)
        if re.search(r"(^|[\s/\"'=<>|;&(])\.\.($|[\s/\"';|&<>()])", command):
            return PolicyDecision(
                allowed=False,
                reason="Path traversal outside sandbox workspace blocked",
                matched_patterns=["../"],
            )

        # 4b. Split-flag recursive force delete guard (e.g., `rm -r -f`, `rm --recursive --force`)
        if re.search(r"\brm\b", lower) and (
            (re.search(r"(\s-[a-z]*r|\s--recursive\b)", lower)
             and re.search(r"(\s-[a-z]*f|\s--force\b)", lower))
        ):
            return PolicyDecision(
                allowed=False,
                reason="Destructive rm command blocked",
                matched_patterns=["rm -r -f"],
            )

        # 5. Block home-relative (`~/`) and absolute paths outside sandbox (no prefix bypass)
        if re.search(r"(^|[\s\"'=<>|;&(])~(?:/|$|[\s\"';|&<>()])", command):
            return PolicyDecision(
                allowed=False,
                reason="Home directory access outside sandbox root denied",
                matched_patterns=["~/"],
            )

        for m in re.finditer(r"(?:^|[\s\"'=<>|;&(])(/(?:[^\s\"'`;|&<>()]*))", command):
            token = m.group(1)
            resolved = Path(token).resolve()
            if not resolved.is_relative_to(self.sandbox_root):
                return PolicyDecision(
                    allowed=False,
                    reason=f"Access outside sandbox root denied: {token}",
                    matched_patterns=[token],
                )

        return PolicyDecision(allowed=True, reason="Policy gate passed", matched_patterns=[])


class PTYTerminal:
    """Sandboxed PTY terminal emitting binary `0x03` ACTION_OS slots."""

    def __init__(self, sandbox_root: Path, policy_gate: SecurityPolicyGate, timeout_s: float = 5.0):
        self.sandbox_root = sandbox_root.resolve()
        self.sandbox_root.mkdir(parents=True, exist_ok=True)
        self.policy_gate = policy_gate
        self.timeout_s = timeout_s

    def run(
        self,
        command: str,
        context_payloads: Optional[List[TaggedPayload]] = None,
    ) -> Tuple[PolicyDecision, bytes, int, str]:
        """Returns `(decision, binary_0x03_packet, exit_code, stdout_text)`."""
        decision = self.policy_gate.check_payload_for_action(command, context_payloads)
        if not decision.allowed:
            msg = f"BLOCKED: {decision.reason}\n".encode("utf-8")
            pkt = NativeActionCodec.pack_pty(msg, 126)
            return decision, pkt, 126, msg.decode("utf-8")

        safe_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(self.sandbox_root),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        stdout_bytes = b""
        rc = 1
        try:
            master_fd, slave_fd = pty.openpty()
        except OSError:
            # Fallback to piped subprocess only when PTY allocation itself fails.
            try:
                proc2 = subprocess.run(
                    ["/bin/sh", "-c", command],
                    cwd=str(self.sandbox_root),
                    env=safe_env,
                    capture_output=True,
                    timeout=self.timeout_s,
                    check=False,
                )
                rc = int(proc2.returncode)
                stdout_bytes = proc2.stdout + proc2.stderr
            except subprocess.TimeoutExpired:
                rc = 124
                stdout_bytes = b"TIMEOUT\n"
            pkt = NativeActionCodec.pack_pty(stdout_bytes, rc)
            return decision, pkt, rc, stdout_bytes.decode("utf-8", errors="replace")

        proc: Optional[subprocess.Popen[bytes]] = None
        try:
            proc = subprocess.Popen(
                ["/bin/sh", "-c", command],
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                cwd=str(self.sandbox_root),
                env=safe_env,
                close_fds=True,
            )
            os.close(slave_fd)
            slave_fd = -1
            chunks: List[bytes] = []
            deadline = time.monotonic() + self.timeout_s
            timed_out = False
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    timed_out = True
                    proc.kill()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
                    rc = 124
                    stdout_bytes = b"TIMEOUT\n"
                    break
                ready, _, _ = select.select([master_fd], [], [], min(0.05, remaining))
                if ready:
                    try:
                        chunk = os.read(master_fd, 4096)
                        if not chunk:
                            break
                        chunks.append(chunk)
                    except OSError:
                        break
                if proc.poll() is not None and not ready:
                    break
            if not timed_out:
                rem_wait = max(0.05, deadline - time.monotonic())
                try:
                    proc.wait(timeout=rem_wait)
                    rc = int(proc.returncode or 0)
                    stdout_bytes = b"".join(chunks)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=1.0)
                    rc = 124
                    stdout_bytes = b"TIMEOUT\n"
        finally:
            if slave_fd >= 0:
                os.close(slave_fd)
            os.close(master_fd)

        pkt = NativeActionCodec.pack_pty(stdout_bytes, rc)
        return decision, pkt, rc, stdout_bytes.decode("utf-8", errors="replace")


def _is_non_global_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return not ip.is_global


def _is_private_or_metadata_host(hostname: str) -> bool:
    if not hostname:
        return True
    low = hostname.lower().strip("[]")
    if low in ("localhost", "127.0.0.1", "::1", "0.0.0.0", "metadata.google.internal"):
        return True
    try:
        ip = ipaddress.ip_address(low)
        return _is_non_global_ip(ip)
    except ValueError:
        try:
            infos = socket.getaddrinfo(low, None)
            if not infos:
                return True
            for info in infos:
                ip = ipaddress.ip_address(info[4][0])
                if _is_non_global_ip(ip):
                    return True
        except OSError:
            # Fail closed when DNS resolution fails.
            return True
    return False


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validates every HTTP redirect target against SSRF guards."""

    def __init__(self, allow_local_test: bool):
        super().__init__()
        self.allow_local_test = allow_local_test

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme not in ("http", "https"):
            raise PermissionError(f"SSRF guard blocked redirect scheme: {parsed.scheme}")
        host = parsed.hostname or ""
        if not self.allow_local_test and _is_private_or_metadata_host(host):
            raise PermissionError(f"SSRF guard blocked redirect to private/local host: {host}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class NetFetchClient:
    """HTTP/HTTPS fetcher (`0x04`) converting HTML -> Markdown and strictly tagging `UNTRUSTED_WEB`."""

    def __init__(self, allow_local_test: bool = False, timeout_s: float = 5.0):
        self.allow_local_test = allow_local_test
        self.timeout_s = timeout_s

    @staticmethod
    def html_to_markdown(html: str) -> str:
        soup = BeautifulSoup(html, "html.parser")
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

    def fetch(self, url: str) -> Tuple[bytes, TaggedPayload]:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {parsed.scheme}")
        host = parsed.hostname or ""
        if not self.allow_local_test and _is_private_or_metadata_host(host):
            raise PermissionError(f"SSRF guard blocked private/local host: {host}")

        pkt = NativeActionCodec.pack_net_fetch(url)
        req = urllib.request.Request(url, headers={"User-Agent": "OMNI-PEB/0.1"})
        opener = urllib.request.build_opener(_SafeRedirectHandler(self.allow_local_test))
        with opener.open(req, timeout=self.timeout_s) as resp:
            raw = resp.read(256 * 1024).decode("utf-8", errors="replace")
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
        self.patcher = DeltaTilePatcher(tile_size=tile_size, eps=eps, use_rust=True)
        self.last_frame: Optional[np.ndarray] = None

    def observe_frame(self, frame: np.ndarray) -> Tuple[List[DeltaTileRecord], int]:
        if self.last_frame is None or self.last_frame.shape != frame.shape:
            self.last_frame = np.zeros_like(frame)
        recs, total = self.patcher.diff(self.last_frame, frame)
        self.last_frame = frame.copy()
        return recs, total

    def emit_mouse(self, dx: int, dy: int, btn: int, context: Optional[List[TaggedPayload]] = None) -> Tuple[PolicyDecision, Optional[bytes]]:
        dec = self.policy_gate.check_payload_for_action("mouse_move", context)
        if not dec.allowed:
            return dec, None
        return dec, NativeActionCodec.pack_mouse(dx, dy, btn)

    def emit_keyboard(self, scancode: int, state: int, context: Optional[List[TaggedPayload]] = None) -> Tuple[PolicyDecision, Optional[bytes]]:
        dec = self.policy_gate.check_payload_for_action("key_event", context)
        if not dec.allowed:
            return dec, None
        return dec, NativeActionCodec.pack_keyboard(scancode, state)

    def emit_browser_nav(self, url: str, context: Optional[List[TaggedPayload]] = None) -> Tuple[PolicyDecision, Optional[bytes]]:
        dec = self.policy_gate.check_payload_for_action(f"navigate {url}", context)
        if not dec.allowed:
            return dec, None
        return dec, NativeActionCodec.pack_browser_action(url.encode("utf-8"))


class EpistemicUncertaintyTrigger:
    """Triggers autonomous web research when PEB energy or decoder entropy exceeds thresholds."""

    def __init__(self, energy_threshold: float = 0.45, entropy_threshold: float = 3.2):
        self.energy_threshold = energy_threshold
        self.entropy_threshold = entropy_threshold

    @staticmethod
    def mean_decoder_entropy(logits: torch.Tensor) -> float:
        probs = torch.softmax(logits.detach().float(), dim=-1)
        log_p = torch.log(probs.clamp_min(1e-12))
        ent = -(probs * log_p).sum(dim=-1)
        return float(ent.mean().item())

    def should_research(self, peb_energy_final: float, decoder_logits: torch.Tensor) -> Dict:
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
        self.policy_gate = SecurityPolicyGate(self.sandbox_root)
        self.terminal = PTYTerminal(self.sandbox_root, self.policy_gate)
        self.net = NetFetchClient(allow_local_test=allow_local_test)
        self.browser = BrowserDeltaInterface(self.policy_gate)
        self.epistemic = EpistemicUncertaintyTrigger()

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
