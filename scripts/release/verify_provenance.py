#!/usr/bin/env python3
"""Verify package build metadata, checksums, and optional SSH release signatures.

A missing signature is reported as a release blocker. This script never creates a
signature and never treats an unsigned archive as qualified.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def parse_sums(data):
    result = {}
    for line in data.decode("utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        if name in result:
            raise ValueError(f"duplicate checksum entry: {name}")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest.lower()):
            raise ValueError(f"invalid checksum: {name}")
        result[name] = digest.lower()
    return result


def verify_archive(path, source_root=None):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("duplicate archive member")
        files = {name: archive.read(name) for name in names}
        if "BUILD.json" not in files or "SHA256SUMS" not in files:
            raise ValueError("archive lacks BUILD.json or SHA256SUMS")
        sums = parse_sums(files["SHA256SUMS"])
        expected = set(names) - {"SHA256SUMS"}
        if set(sums) != expected:
            raise ValueError("SHA256SUMS inventory does not match archive members")
        for name, digest in sums.items():
            if sha(files[name]) != digest:
                raise ValueError(f"checksum mismatch: {name}")
        build = json.loads(files["BUILD.json"])
        binary = build.get("binary")
        if not isinstance(binary, str) or binary not in files:
            raise ValueError("BUILD.json binary is absent")
        if build.get("sha256") != sums[binary] or build.get("bytes") != len(files[binary]):
            raise ValueError("BUILD.json binary metadata does not match archive")
        version = build.get("version")
        target = build.get("target")
        if not isinstance(version, str) or not isinstance(target, str):
            raise TypeError("BUILD.json lacks version or target")
        if path.name != f"mn-{version}-{target}.zip":
            raise ValueError("archive name does not match BUILD.json identity")
        if build.get("independent_builds") != 2:
            raise ValueError("BUILD.json does not record two independent builds")
        source_commit = build.get("source_commit")
        if source_commit is not None and (
            not isinstance(source_commit, str)
            or len(source_commit) != 40
            or any(character not in "0123456789abcdef" for character in source_commit.lower())
        ):
            raise ValueError("BUILD.json source_commit is not a full hexadecimal Git SHA")
        identity = build.get("build_identity")
        if not isinstance(identity, dict):
            raise TypeError("BUILD.json build_identity is absent or invalid")
        expected_identity = {
            "repository": (str, type(None)),
            "workflow": (str, type(None)),
            "run_id": (str, type(None)),
            "run_attempt": (str, type(None)),
            "ref": (str, type(None)),
            "sha": (str, type(None)),
        }
        if set(identity) != set(expected_identity):
            raise ValueError("BUILD.json build_identity fields are invalid")
        for field, types in expected_identity.items():
            if not isinstance(identity[field], types):
                raise TypeError(f"BUILD.json build_identity.{field} has invalid type")
        if identity["sha"] is not None and (
            len(identity["sha"]) != 40
            or any(character not in "0123456789abcdef" for character in identity["sha"].lower())
        ):
            raise ValueError("BUILD.json build_identity.sha is not a full hexadecimal Git SHA")
        if source_commit is not None and identity["sha"] is not None and source_commit != identity["sha"]:
            raise ValueError("BUILD.json source_commit disagrees with hosted build identity SHA")
        inputs = build.get("inputs")
        if not isinstance(inputs, dict) or not inputs:
            raise ValueError("BUILD.json has no source input hashes")
        if source_root is not None:
            for name, digest in inputs.items():
                source = source_root / name
                if not source.is_file() or sha(source.read_bytes()) != digest:
                    raise ValueError(f"source input mismatch: {name}")
        return {"archive": str(path), "version": version, "target": target,
                "binary": binary, "binary_sha256": sums[binary], "input_count": len(inputs),
                "source_commit": source_commit,
                "hosted_provenance": (
                    "COMPLETE"
                    if all(value is not None for value in identity.values())
                    else "PARTIAL"
                    if any(value is not None for value in identity.values())
                    else "NOT_AVAILABLE"
                ),
                "signature": "NOT EXECUTED"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--source-root", type=Path, help="source tree to compare against BUILD.json inputs")
    parser.add_argument("--signature", type=Path, help="detached SSH signature for the archive SHA256SUMS")
    parser.add_argument("--allowed-signers", type=Path, help="ssh-keygen allowed signers file")
    parser.add_argument("--signer-identity", default="release", help="allowed-signers identity (default: release)")
    args = parser.parse_args()
    try:
        report = verify_archive(args.archive, args.source_root.resolve() if args.source_root else None)
    except (OSError, TypeError, ValueError, json.JSONDecodeError, zipfile.BadZipFile) as error:
        print(json.dumps({"status": "FAIL", "error": str(error)}, indent=2))
        return 1

    if args.signature and args.allowed_signers:
        command = ["ssh-keygen", "-Y", "verify", "-f", str(args.allowed_signers), "-I", args.signer_identity, "-n", "mongolia-release", "-s", str(args.signature)]
        with zipfile.ZipFile(args.archive) as archive:
            signed_data = archive.read("SHA256SUMS")
        result = subprocess.run(
            command,
            input=signed_data,
            capture_output=True,
            check=False,
        )
        report["signature"] = "PASS" if result.returncode == 0 else "FAIL"
        if result.returncode != 0:
            report["signature_error"] = (result.stderr or result.stdout).decode(errors="replace").strip()
    elif args.signature or args.allowed_signers:
        report["signature"] = "BLOCKED"
        report["signature_error"] = "--signature and --allowed-signers must be supplied together"
    else:
        report["signature"] = "NOT EXECUTED"

    report["status"] = "PASS" if report["signature"] == "PASS" else "HOLD"
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
