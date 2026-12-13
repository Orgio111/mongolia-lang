#!/usr/bin/env python3
"""C20 stable release gate (bounded). Verifies what exists today; never promotes
0.4.0-dev.3 to v1.0.0. Exit 0 = gate evidence collected (HOLD or PASS with reasons),
exit 1 = a local mandatory check failed."""
import json, subprocess, sys, hashlib, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def run(cmd, timeout=300):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr)

def main():
    gates = []
    def gate(name, status, detail):
        gates.append({"gate": name, "status": status, "detail": detail})

    # version consistency: workspace version == CLI --version
    toml = (ROOT / "Cargo.toml").read_text()
    m = re.search(r'^\s*version\s*=\s*"([^"]+)"', toml, re.M)
    ws_version = m.group(1) if m else "?"
    rc, out = run([str(ROOT / "target/debug/mn"), "--version"], timeout=30) if (ROOT / "target/debug/mn").exists() else (1, "mn missing")
    bin_version = out.strip().removeprefix("mn ").strip()
    gate("version_consistency", "PASS" if bin_version == ws_version else "FAIL",
         f"workspace={ws_version} binary={bin_version}")

    # conflict markers in tracked manifests
    rc2, out2 = run(["git", "grep", "-nE", "^(<<<<<<<|>>>>>>>|=======)$", "--", "Cargo.toml", "Cargo.lock"], timeout=30)
    gate("source_integrity_markers", "PASS" if rc2 == 1 else "FAIL",
         "no conflict markers" if rc2 == 1 else out2.strip()[:200])

    # cargo metadata locked
    rc3, _ = run(["cargo", "metadata", "--locked", "--format-version", "1", "--no-deps"], timeout=120)
    gate("cargo_metadata_locked", "PASS" if rc3 == 0 else "FAIL", f"rc={rc3}")

    # SBOM inventory scripts (existence + run when cheap)
    sbom_ok = all((ROOT / p).exists() for p in ("scripts/release/inventory.py", "scripts/release/check_sbom.py"))
    gate("sbom_tooling", "PASS" if sbom_ok else "BLOCKED",
         "inventory.py/check_sbom.py present" if sbom_ok else "missing SBOM tooling")

    # provenance verifier exists
    prov = (ROOT / "scripts/release/verify_provenance.py").exists()
    gate("provenance_verifier", "PASS" if prov else "BLOCKED",
         "unsigned archive = blocker by design; signing key absent locally")

    # cargo-audit
    rc4, _ = run(["cargo", "audit", "--version"], timeout=60)
    gate("cargo_audit_available", "PASS" if rc4 == 0 else "BLOCKED", f"rc={rc4}")

    # hosted CI evidence: workflows exist; runtime evidence is external
    wf = sorted(p.name for p in (ROOT / ".github/workflows").glob("*.yml"))
    gate("hosted_ci_runtime", "NOT_EXECUTED", f"workflows={wf}; run evidence is on GitHub, not local")

    # foreign runtime: compile-only already recorded in C15
    gate("cross_platform_runtime", "BLOCKED", "C15 compile-only; Windows/macOS/ARM/WASM runtime not qualified locally")

    # physical GPU/NPU
    gate("physical_gpu_npu", "BLOCKED", "OpenVINO GPU bounded evidence in RELEASE_QUALIFICATION.md; NPU not qualified")

    # artifact signing
    sign = (ROOT / "scripts/release/sign.sh").exists()
    gate("artifact_signing", "NOT_EXECUTED", "sign.sh present" if sign else "sign.sh missing; key absent -> unsigned by design")

    failed = [g for g in gates if g["status"] == "FAIL"]
    decision = "HOLD" if failed or any(g["status"] in ("BLOCKED", "NOT_EXECUTED") for g in gates) else "PASS"
    if failed:
        decision = "HOLD"
    git_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    rec = {"phase": "C20", "decision": decision, "candidate_version": ws_version, "git_head": git_sha, "gates": gates,
           "note": "v1.0.0 is NOT claimed. 0.4.0-dev.3 bounded scope only. See C20_ACCEPTANCE_DECISION.md."}
    vdir = ROOT / "verification/c20"; vdir.mkdir(parents=True, exist_ok=True)
    (vdir / "C20_RELEASE_GATE.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({"phase": "C20", "decision": decision, "candidate": ws_version, "failed": [g["gate"] for g in failed]}, indent=2))
    return 1 if failed else 0

if __name__ == "__main__":
    raise SystemExit(main())
