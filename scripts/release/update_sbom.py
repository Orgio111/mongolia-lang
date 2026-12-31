"""Deterministically sync release/SBOM.spdx.json and release/SBOM-complete.spdx.json (F01 / VXN-104)."""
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


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
            "created": "2026-12-30T00:00:00Z",
            "creators": ["Tool: Mongolia release inventory 2"],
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


def _spdx_safe_id(raw: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ".-" else "-" for ch in raw)


def build_complete_spdx(root: Path = ROOT, base_spdx: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build multi-ecosystem SPDX-2.3 SBOM covering all Cargo locks, Python omni_peb, C runtime, and optional backends."""
    base = base_spdx if base_spdx is not None else build_spdx(root)
    packages = list(base["packages"])
    seen_ids = {p["SPDXID"] for p in packages}
    links = list(base["relationships"])

    def add_pkg(
        name: str,
        version: str,
        license_declared: str,
        download_location: str = "NOASSERTION",
        sha256: str | None = None,
        rel_type: str = "CONTAINS",
    ) -> None:
        spdx_id = f"SPDXRef-{_spdx_safe_id(name)}-{_spdx_safe_id(version)}"
        if spdx_id in seen_ids:
            return
        seen_ids.add(spdx_id)
        entry: dict[str, Any] = {
            "SPDXID": spdx_id,
            "name": name,
            "versionInfo": version,
            "downloadLocation": download_location,
            "filesAnalyzed": False,
            "licenseConcluded": "NOASSERTION",
            "copyrightText": "NOASSERTION",
            "licenseDeclared": license_declared,
        }
        if sha256:
            entry["checksums"] = [{"algorithm": "SHA256", "checksumValue": sha256}]
        packages.append(entry)
        links.append(
            {
                "spdxElementId": "SPDXRef-DOCUMENT",
                "relationshipType": rel_type,
                "relatedSpdxElement": spdx_id,
            }
        )

    # Lockfile integrity nodes.
    for rel_lock, pkg_name in (
        ("Cargo.lock", "lockfile-root-Cargo.lock"),
        ("rust_core/Cargo.lock", "lockfile-rust_core-Cargo.lock"),
        ("fuzz/Cargo.lock", "lockfile-fuzz-Cargo.lock"),
    ):
        lp = root / rel_lock
        if lp.is_file():
            digest = _sha256_file(lp)
            add_pkg(pkg_name, digest[:12], "CC0-1.0", f"file://{rel_lock}", digest, "DESCRIBES")
            if rel_lock != "Cargo.lock":
                lock_data = tomllib.loads(lp.read_text(encoding="utf-8"))
                for cp in lock_data.get("package", []):
                    cname = cp["name"]
                    cver = cp["version"]
                    csum = cp.get("checksum")
                    src = (
                        f"https://static.crates.io/crates/{cname}/{cname}-{cver}.crate"
                        if csum
                        else "NOASSERTION"
                    )
                    add_pkg(
                        cname,
                        cver,
                        "NOASSERTION",
                        src,
                        csum,
                        "BUILD_TOOL_OF" if rel_lock.startswith("fuzz/") else "DEPENDS_ON",
                    )

    # Native C runtime.
    c_rt = root / "bootstrap/runtime/mn_runtime.c"
    if c_rt.is_file():
        add_pkg(
            "mn-c-runtime",
            "0.4.0-dev.3",
            "MIT OR Apache-2.0",
            "file://bootstrap/runtime/mn_runtime.c",
            _sha256_file(c_rt),
            "DESCRIBES",
        )

    # Python omni_peb module & optional ecosystem dependencies.
    add_pkg("omni_peb", "0.4.0-dev.3", "MIT OR Apache-2.0", "file://omni_peb", None, "DESCRIBES")
    for py_name, py_lic in (
        ("python-stdlib", "PSF-2.0"),
        ("cryptography-optional", "Apache-2.0 OR BSD-3-Clause"),
        ("torch-optional", "BSD-3-Clause"),
        ("numpy-optional", "BSD-3-Clause"),
        ("cuda-toolkit-optional", "Proprietary"),
        ("openvino-runtime-optional", "Apache-2.0"),
    ):
        add_pkg(py_name, "unpinned-optional", py_lic, "NOASSERTION", None, "OPTIONAL_DEPENDENCY_OF")

    combined = hashlib.sha256(
        json.dumps(
            {
                rel: _sha256_file(root / rel)
                for rel in ("Cargo.lock", "rust_core/Cargo.lock", "fuzz/Cargo.lock")
                if (root / rel).is_file()
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    return {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": f'{base["name"]}-complete',
        "documentNamespace": f"urn:mn:spdx:complete:{combined}",
        "creationInfo": base["creationInfo"],
        "documentDescribes": base["documentDescribes"],
        "packages": sorted(packages, key=lambda x: (x["name"], x["versionInfo"])),
        "relationships": sorted(
            links,
            key=lambda x: (x["spdxElementId"], x["relatedSpdxElement"], x["relationshipType"]),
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
    complete = build_complete_spdx(ROOT, spdx)
    (OUT / "SBOM-complete.spdx.json").write_text(
        json.dumps(complete, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if args.cyclonedx is not None:
        args.cyclonedx.parent.mkdir(parents=True, exist_ok=True)
        args.cyclonedx.write_text(
            json.dumps(build_cyclonedx(complete), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print(
        f"Synced release/SBOM.spdx.json ({len(spdx['packages'])} packages) and "
        f"release/SBOM-complete.spdx.json ({len(complete['packages'])} packages)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
