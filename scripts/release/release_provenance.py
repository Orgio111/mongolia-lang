"""Deterministic reproducible archive builder, SHA256SUMS, SLSA provenance, and Ed25519 sign/verify (F04)."""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_reproducible_archive(src_dir: Path, out_path: Path, source_date_epoch: int = 0) -> str:
    """Create a bit-for-bit reproducible .tar.gz archive from src_dir."""
    files = sorted(p for p in src_dir.rglob("*") if p.is_file())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tf:
            for p in files:
                rel = p.relative_to(src_dir).as_posix()
                data = p.read_bytes()
                ti = tarfile.TarInfo(name=rel)
                ti.size = len(data)
                ti.mtime = int(source_date_epoch)
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                ti.mode = 0o755 if (p.stat().st_mode & 0o111) else 0o644
                tf.addfile(ti, io.BytesIO(data))
    out_path.write_bytes(raw.getvalue())
    return sha256_file(out_path)


def write_sha256sums(artifacts: list[Path], out_path: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    lines: list[str] = []
    for art in sorted(artifacts, key=lambda p: p.name):
        d = sha256_file(art)
        digests[art.name] = d
        lines.append(f"{d}  {art.name}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return digests


def build_provenance(
    archive: Path,
    sbom: Path,
    source_commit: str,
    builder_id: str = "https://github.com/Orgio111/mongolia-lang/actions",
) -> dict[str, Any]:
    archive_sha = sha256_file(archive)
    sbom_sha = sha256_file(sbom)
    return {
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [
            {
                "name": archive.name,
                "digest": {"sha256": archive_sha},
            }
        ],
        "predicateType": "https://slsa.dev/provenance/v1",
        "predicate": {
            "buildDefinition": {
                "buildType": "https://mongolia-lang.dev/reproducible-tarball/v1",
                "externalParameters": {
                    "sourceCommit": source_commit,
                    "sbomSha256": sbom_sha,
                    "sbomName": sbom.name,
                },
            },
            "runDetails": {
                "builder": {"id": builder_id},
            },
        },
    }


def generate_keypair(priv_path: Path, pub_path: Path) -> None:
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    priv_path.parent.mkdir(parents=True, exist_ok=True)
    pub_path.parent.mkdir(parents=True, exist_ok=True)
    priv_path.write_bytes(
        priv.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    os.chmod(priv_path, 0o600)
    pub_path.write_bytes(
        pub.public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )


def sign_file(target: Path, priv_path: Path, sig_path: Path) -> None:
    priv = serialization.load_pem_private_key(priv_path.read_bytes(), password=None)
    if not isinstance(priv, Ed25519PrivateKey):
        raise TypeError("expected Ed25519 private key")
    sig = priv.sign(target.read_bytes())
    sig_path.write_text(base64.b64encode(sig).decode("ascii") + "\n", encoding="utf-8")


def verify_file(target: Path, pub_path: Path, sig_path: Path) -> bool:
    pub = serialization.load_pem_public_key(pub_path.read_bytes())
    if not isinstance(pub, Ed25519PublicKey):
        raise TypeError("expected Ed25519 public key")
    sig = base64.b64decode(sig_path.read_text(encoding="utf-8").strip())
    try:
        pub.verify(sig, target.read_bytes())
        return True
    except InvalidSignature:
        return False


def verify_provenance(prov_path: Path, archive: Path, sbom: Path) -> tuple[bool, str]:
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    if prov.get("_type") != "https://in-toto.io/Statement/v1":
        return False, "unexpected statement _type"
    if prov.get("predicateType") != "https://slsa.dev/provenance/v1":
        return False, "unexpected predicateType"
    subjects = prov.get("subject", [])
    if not subjects:
        return False, "empty subject"
    exp_arch = subjects[0].get("digest", {}).get("sha256")
    if exp_arch != sha256_file(archive):
        return False, "archive SHA-256 mismatch"
    ext = prov.get("predicate", {}).get("buildDefinition", {}).get("externalParameters", {})
    if ext.get("sbomSha256") != sha256_file(sbom):
        return False, "SBOM SHA-256 mismatch"
    return True, "ok"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_kg = sub.add_parser("keygen")
    p_kg.add_argument("--priv", type=Path, required=True)
    p_kg.add_argument("--pub", type=Path, required=True)

    p_b = sub.add_parser("build")
    p_b.add_argument("--src", type=Path, required=True)
    p_b.add_argument("--out", type=Path, required=True)
    p_b.add_argument("--sbom", type=Path, required=True)
    p_b.add_argument("--provenance", type=Path, required=True)
    p_b.add_argument("--commit", required=True)
    p_b.add_argument("--epoch", type=int, default=int(os.environ.get("SOURCE_DATE_EPOCH", "0")))

    p_s = sub.add_parser("sign")
    p_s.add_argument("--file", type=Path, required=True)
    p_s.add_argument("--priv", type=Path, required=True)
    p_s.add_argument("--sig", type=Path, required=True)

    p_v = sub.add_parser("verify")
    p_v.add_argument("--file", type=Path, required=True)
    p_v.add_argument("--pub", type=Path, required=True)
    p_v.add_argument("--sig", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "keygen":
        generate_keypair(args.priv, args.pub)
        print(f"Generated Ed25519 keypair: {args.pub}")
        return 0
    if args.cmd == "build":
        digest = build_reproducible_archive(args.src, args.out, args.epoch)
        prov = build_provenance(args.out, args.sbom, args.commit)
        args.provenance.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
        print(f"Built {args.out} sha256={digest}")
        return 0
    if args.cmd == "sign":
        sign_file(args.file, args.priv, args.sig)
        print(f"Signed {args.file} -> {args.sig}")
        return 0
    if args.cmd == "verify":
        ok = verify_file(args.file, args.pub, args.sig)
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
