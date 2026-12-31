"""Check production SPDX identities, SPDX-2.3 schema, and digests against Cargo locks (F01 / VXN-104)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tomllib

REQUIRED_WORKSPACE_CRATES = (
    "mn-backend-openvino",
    "mn-cache",
    "mn-cli",
    "mn-core",
    "mn-ffi",
    "mn-lsp",
    "mn-train",
    "mn-verify",
)

REQUIRED_TOP_LEVEL_KEYS = (
    "spdxVersion",
    "dataLicense",
    "SPDXID",
    "name",
    "documentNamespace",
    "creationInfo",
    "packages",
    "relationships",
)


def validate_spdx_schema(sbom: dict, *, require_workspace_crates: bool = True) -> list[str]:
    """Validate SPDX-2.3 structural integrity, unique SPDXIDs, licenses, and relationships."""
    errors: list[str] = []
    for key in REQUIRED_TOP_LEVEL_KEYS:
        if key not in sbom:
            errors.append(f"missing top-level SPDX key: {key}")
    if sbom.get("spdxVersion") != "SPDX-2.3":
        errors.append(f"unsupported spdxVersion: {sbom.get('spdxVersion')!r}")
    if sbom.get("dataLicense") != "CC0-1.0":
        errors.append(f"unexpected dataLicense: {sbom.get('dataLicense')!r}")
    if sbom.get("SPDXID") != "SPDXRef-DOCUMENT":
        errors.append(f"unexpected document SPDXID: {sbom.get('SPDXID')!r}")
    creation = sbom.get("creationInfo")
    if not isinstance(creation, dict) or not creation.get("created") or not creation.get("creators"):
        errors.append("invalid creationInfo (requires created and creators)")

    packages = sbom.get("packages", [])
    if not isinstance(packages, list) or not packages:
        errors.append("packages must be a non-empty list")
        return errors

    spdx_ids: set[str] = {"SPDXRef-DOCUMENT"}
    seen_pkg_ids: set[str] = set()
    names: set[str] = set()
    for p in packages:
        if not isinstance(p, dict):
            errors.append("package entry must be an object")
            continue
        pid = p.get("SPDXID")
        name = p.get("name")
        ver = p.get("versionInfo")
        lic = p.get("licenseDeclared")
        if not pid or not isinstance(pid, str):
            errors.append(f"package missing SPDXID: {name}")
        elif pid in seen_pkg_ids:
            errors.append(f"duplicate SPDXID: {pid}")
        else:
            seen_pkg_ids.add(pid)
            spdx_ids.add(pid)
        if not name or not ver:
            errors.append(f"package missing name/versionInfo: {pid}")
        else:
            names.add(name)
        if not lic or not isinstance(lic, str):
            errors.append(f"package missing licenseDeclared: {name}@{ver}")
        for csum in p.get("checksums", []):
            if csum.get("algorithm") == "SHA256":
                val = csum.get("checksumValue", "")
                if len(val) != 64 or any(c not in "0123456789abcdef" for c in val.lower()):
                    errors.append(f"invalid SHA256 checksum on {name}@{ver}")

    if require_workspace_crates:
        for crate in REQUIRED_WORKSPACE_CRATES:
            if crate not in names:
                errors.append(f"missing required workspace crate: {crate}")

    for doc_ref in sbom.get("documentDescribes", []):
        if doc_ref not in spdx_ids:
            errors.append(f"documentDescribes references unknown SPDXID: {doc_ref}")

    for rel in sbom.get("relationships", []):
        src = rel.get("spdxElementId")
        dst = rel.get("relatedSpdxElement")
        rtype = rel.get("relationshipType")
        if not rtype:
            errors.append(f"relationship missing relationshipType: {rel}")
        if src not in spdx_ids:
            errors.append(f"relationship references unknown source SPDXID: {src}")
        if dst not in spdx_ids and dst != "NONE" and dst != "NOASSERTION":
            errors.append(f"relationship references unknown target SPDXID: {dst}")

    return errors


def differences(lock_bytes: bytes, sbom: dict) -> list[str]:
    """Compare Cargo.lock identities and digests against release/SBOM.spdx.json."""
    lock = tomllib.loads(lock_bytes.decode("utf-8"))
    expected = {(p["name"], p["version"]): p for p in lock["package"]}
    entries = sbom.get("packages", [])
    actual = {(p["name"], p["versionInfo"]): p for p in entries}
    errors: list[str] = []
    if len(actual) != len(entries):
        errors.append("duplicate SPDX package identity")
    digest = hashlib.sha256(lock_bytes).hexdigest()
    if sbom.get("documentNamespace") != f"urn:mn:spdx:{digest}":
        errors.append("SPDX namespace does not match Cargo.lock SHA-256")
    for name, version in sorted(expected.keys() - actual.keys()):
        errors.append(f"missing {name}@{version}")
    for name, version in sorted(actual.keys() - expected.keys()):
        errors.append(f"obsolete {name}@{version}")
    for key in sorted(expected.keys() & actual.keys()):
        package = expected[key]
        if "checksum" in package:
            hashes = [
                x["checksumValue"]
                for x in actual[key].get("checksums", [])
                if x.get("algorithm") == "SHA256"
            ]
            if hashes != [package["checksum"]]:
                errors.append("digest mismatch " + "@".join(key))
    errors.extend(validate_spdx_schema(sbom, require_workspace_crates=True))
    return errors


def check_complete_sbom(root: Path, complete_path: Path) -> list[str]:
    """Validate optional multi-lockfile SBOM-complete.spdx.json."""
    sbom = json.loads(complete_path.read_text(encoding="utf-8"))
    errors = validate_spdx_schema(sbom, require_workspace_crates=True)
    by_name = {p["name"]: p for p in sbom.get("packages", [])}
    for rel_lock, pkg_name in (
        ("Cargo.lock", "lockfile-root-Cargo.lock"),
        ("rust_core/Cargo.lock", "lockfile-rust_core-Cargo.lock"),
        ("fuzz/Cargo.lock", "lockfile-fuzz-Cargo.lock"),
        ("bootstrap/runtime/mn_runtime.c", "mn-c-runtime"),
    ):
        path = root / rel_lock
        if not path.is_file():
            continue
        if pkg_name not in by_name:
            errors.append(f"SBOM-complete missing component {pkg_name}")
            continue
        expected_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        actual_shas = [
            c["checksumValue"]
            for c in by_name[pkg_name].get("checksums", [])
            if c.get("algorithm") == "SHA256"
        ]
        if actual_shas != [expected_sha]:
            errors.append(f"SBOM-complete SHA-256 mismatch on {pkg_name}")
    return errors


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    errors = differences(
        (root / "Cargo.lock").read_bytes(),
        json.loads((root / "release/SBOM.spdx.json").read_text(encoding="utf-8")),
    )
    complete_path = root / "release/SBOM-complete.spdx.json"
    if complete_path.is_file():
        errors.extend(check_complete_sbom(root, complete_path))
    print("\n".join(errors) if errors else "Production identities, SPDX-2.3 schema, and archive digests agree")
    sys.exit(bool(errors))
