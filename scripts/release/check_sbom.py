"""Check production SPDX identities and registry digests against the committed Cargo lock."""
import hashlib
import json
from pathlib import Path
import sys
import tomllib


def differences(lock_bytes, sbom):
    lock = tomllib.loads(lock_bytes.decode())
    expected = {(p["name"], p["version"]): p for p in lock["package"]}
    entries = sbom["packages"]
    actual = {(p["name"], p["versionInfo"]): p for p in entries}
    errors = []
    if len(actual) != len(entries):
        errors.append("duplicate SPDX package identity")
    digest = hashlib.sha256(lock_bytes).hexdigest()
    if sbom["documentNamespace"] != f"urn:mn:spdx:{digest}":
        errors.append("SPDX namespace does not match Cargo.lock SHA-256")
    for name, version in sorted(expected.keys() - actual.keys()):
        errors.append(f"missing {name}@{version}")
    for name, version in sorted(actual.keys() - expected.keys()):
        errors.append(f"obsolete {name}@{version}")
    for key in sorted(expected.keys() & actual.keys()):
        package = expected[key]
        if "checksum" in package:
            hashes = [x["checksumValue"] for x in actual[key].get("checksums", [])
                      if x["algorithm"] == "SHA256"]
            if hashes != [package["checksum"]]:
                errors.append("digest mismatch " + "@".join(key))
    return errors


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    errors = differences((root / "Cargo.lock").read_bytes(),
                         json.loads((root / "release/SBOM.spdx.json").read_text()))
    print("\n".join(errors) if errors else "Production identities and archive digests agree")
    sys.exit(bool(errors))
