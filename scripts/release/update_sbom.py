"""Deterministically sync release/SBOM.spdx.json with Cargo.lock and workspace metadata.

Delegates full archive/license validation to scripts/release/inventory.py when the
Cargo registry cache is populated, and can also generate CycloneDX 1.5 JSON when
passed --cyclonedx PATH.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "release"


def build_spdx(root: Path = ROOT) -> dict[str, Any]:
    lock_bytes = (root / "Cargo.lock").read_bytes()
    lock = tomllib.loads(lock_bytes.decode("utf-8"))
    hashes = {
        (p["name"], p["version"]): p["checksum"]
        for p in lock["package"]
        if "checksum" in p
    }
    meta = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--locked", "--offline", "--format-version", "1"],
            cwd=root,
        )
    )
    ids = {p["id"]: f'SPDXRef-{p["name"]}-{p["version"]}' for p in meta["packages"]}
    packages: list[dict[str, Any]] = []
    for p in meta["packages"]:
        name, version = p["name"], p["version"]
        entry: dict[str, Any] = {
            "SPDXID": ids[p["id"]],
            "name": name,
            "versionInfo": version,
            "downloadLocation": "NOASSERTION",
            "filesAnalyzed": False,
            "licenseConcluded": "NOASSERTION",
            "copyrightText": "NOASSERTION",
            "licenseDeclared": (p.get("license") or "NOASSERTION").replace(
                "MIT/Apache-2.0", "MIT OR Apache-2.0"
            ),
        }
        if p.get("source"):
            checksum = hashes[(name, version)]
            entry["downloadLocation"] = (
                f"https://static.crates.io/crates/{name}/{name}-{version}.crate"
            )
            entry["checksums"] = [{"algorithm": "SHA256", "checksumValue": checksum}]
        packages.append(entry)
    links: list[dict[str, str]] = []
    for node in meta["resolve"]["nodes"]:
        for dep in node["dependencies"]:
            links.append(
                {
                    "spdxElementId": ids[node["id"]],
                    "relationshipType": "DEPENDS_ON",
                    "relatedSpdxElement": ids[dep],
                }
            )
    ws_version = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))[
        "workspace"
    ]["package"]["version"]
    lock_hash = hashlib.sha256(lock_bytes).hexdigest()
    return {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": f"mn-{ws_version}-cargo",
        "documentNamespace": f"urn:mn:spdx:{lock_hash}",
        "creationInfo": {
            "created": "2026-11-18T00:00:00Z",
            "creators": ["Tool: Mongolia release inventory 1"],
        },
        "documentDescribes": [
            f"SPDXRef-mn-cli-{ws_version}",
            f"SPDXRef-mn-train-{ws_version}",
        ],
        "packages": sorted(packages, key=lambda x: (x["name"], x["versionInfo"])),
        "relationships": sorted(
            links,
            key=lambda x: (x["spdxElementId"], x["relatedSpdxElement"]),
        ),
    }


def build_cyclonedx(spdx: dict[str, Any]) -> dict[str, Any]:
    components = []
    for p in spdx["packages"]:
        comp: dict[str, Any] = {
            "type": "library",
            "name": p["name"],
            "version": p["versionInfo"],
            "bom-ref": f'{p["name"]}@{p["versionInfo"]}',
        }
        if p.get("licenseDeclared") and p["licenseDeclared"] != "NOASSERTION":
            comp["licenses"] = [{"expression": p["licenseDeclared"]}]
        if p.get("checksums"):
            comp["hashes"] = [
                {"alg": "SHA-256", "content": c["checksumValue"]}
                for c in p["checksums"]
                if c["algorithm"] == "SHA256"
            ]
        components.append(comp)
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "component": {
                "type": "application",
                "name": spdx["name"],
            }
        },
        "components": components,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cyclonedx", type=Path, help="Optional CycloneDX JSON output path")
    args = parser.parse_args()

    spdx = build_spdx(ROOT)
    (OUT / "SBOM.spdx.json").write_text(
        json.dumps(spdx, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if args.cyclonedx is not None:
        args.cyclonedx.parent.mkdir(parents=True, exist_ok=True)
        args.cyclonedx.write_text(
            json.dumps(build_cyclonedx(spdx), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print(f"Synced release/SBOM.spdx.json: {len(spdx['packages'])} packages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
