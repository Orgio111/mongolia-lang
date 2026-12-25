#!/usr/bin/env python3
"""Deterministic Mongolia v1.0.0 release packager, Ed25519 signer, and double-build verifier."""
import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = "1.0.0"
TARGET = "x86_64-unknown-linux-gnu"
EPOCH = 1700000000
ZIP_DT = (2023, 11, 14, 22, 13, 20)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_entries() -> list[tuple[str, Path, int]]:
    """Return sorted (archive_rel_path, source_path, mode) tuples."""
    entries: list[tuple[str, Path, int]] = []
    bins = [
        ("bin/mn", ROOT / "target/release/mn"),
        ("bin/mn-train", ROOT / "target/release/mn-train"),
        ("bin/mn-lsp", ROOT / "target/release/mn-lsp"),
        ("bin/mn-dap", ROOT / "target/release/mn-dap"),
    ]
    s3 = ROOT / "target/selfhost/stage3_mn"
    if s3.is_file():
        bins.append(("bin/mn-selfhost", s3))
    for rel, src in bins:
        if not src.is_file():
            raise SystemExit(f"missing release binary: {src}")
        entries.append((f"mn-{VERSION}-{TARGET}/{rel}", src, 0o755))

    for p in sorted((ROOT / "std").rglob("*.mn")):
        rel = p.relative_to(ROOT).as_posix()
        entries.append((f"mn-{VERSION}-{TARGET}/{rel}", p, 0o644))

    for name in [
        "README.md",
        "LICENSE",
        "LICENSE-MIT",
        "LICENSE-APACHE",
        "SECURITY.md",
        "CHANGELOG.md",
        "release/SBOM.spdx.json",
        "release/SBOM.cdx.json",
    ]:
        p = ROOT / name
        if p.is_file():
            entries.append((f"mn-{VERSION}-{TARGET}/{name}", p, 0o644))

    entries.sort(key=lambda item: item[0])
    return entries


def build_tar_gz(out_path: Path, entries: list[tuple[str, Path, int]]) -> None:
    raw_buf = io.BytesIO()
    with tarfile.open(fileobj=raw_buf, mode="w", format=tarfile.GNU_FORMAT) as tf:
        for arc_name, src, mode in entries:
            data = src.read_bytes()
            ti = tarfile.TarInfo(name=arc_name)
            ti.size = len(data)
            ti.mtime = EPOCH
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
            ti.mode = mode
            tf.addfile(ti, io.BytesIO(data))
    with out_path.open("wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=EPOCH) as gz:
            gz.write(raw_buf.getvalue())


def build_zip(out_path: Path, entries: list[tuple[str, Path, int]]) -> None:
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for arc_name, src, mode in entries:
            zi = zipfile.ZipInfo(filename=arc_name, date_time=ZIP_DT)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o100000 | mode) << 16
            zf.writestr(zi, src.read_bytes())


def stage_bundle(out_dir: Path, entries: list[tuple[str, Path, int]]) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tgz = out_dir / f"mn-{VERSION}-{TARGET}.tar.gz"
    zp = out_dir / f"mn-{VERSION}-{TARGET}.zip"
    build_tar_gz(tgz, entries)
    build_zip(zp, entries)

    sums_lines = [
        f"{sha256_file(tgz)}  {tgz.name}",
        f"{sha256_file(zp)}  {zp.name}",
    ]
    sums = out_dir / "SHA256SUMS"
    sums.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    return {
        "tar_gz_name": tgz.name,
        "tar_gz_bytes": tgz.stat().st_size,
        "tar_gz_sha256": sha256_file(tgz),
        "zip_name": zp.name,
        "zip_bytes": zp.stat().st_size,
        "zip_sha256": sha256_file(zp),
        "sha256sums_sha256": sha256_file(sums),
    }


def sign_and_verify(out_dir: Path, tgz_name: str) -> dict[str, object]:
    mn = str(ROOT / "target/release/mn")
    key_prefix = out_dir / "release-ephemeral"
    # Use deterministic verification key generation inside staging dir (never committed).
    kg = subprocess.run(
        [mn, "release", "keygen", "--out", str(key_prefix)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    pubkey = kg.stdout.strip()
    sums = out_dir / "SHA256SUMS"
    sig = out_dir / "SHA256SUMS.sig"
    subprocess.run(
        [mn, "release", "sign", str(sums), "--key", f"{key_prefix}.key", "--out", str(sig)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    ver = subprocess.run(
        [mn, "release", "verify", str(sums), "--sig", str(sig), "--pubkey", f"{key_prefix}.pub"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    shutil.copy2(f"{key_prefix}.pub", out_dir / "release.pub")
    # Remove private key immediately after verification.
    Path(f"{key_prefix}.key").unlink(missing_ok=True)
    Path(f"{key_prefix}.pub").unlink(missing_ok=True)

    prov = out_dir / "provenance.slsa.json"
    subprocess.run(
        [
            mn,
            "release",
            "sbom",
            "--format",
            "slsa",
            "--subject",
            str(out_dir / tgz_name),
            "-o",
            str(prov),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return {
        "pubkey_hex": pubkey,
        "signature_verified": "VERIFIED" in ver.stdout,
        "provenance_sha256": sha256_file(prov),
    }


def main() -> None:
    verify_repro = "--verify-reproducible" in sys.argv[1:]
    entries = collect_entries()
    dist_dir = ROOT / "dist" / f"v{VERSION}"
    if dist_dir.exists():
        shutil.rmtree(dist_dir)
    primary = stage_bundle(dist_dir, entries)
    sig_info = sign_and_verify(dist_dir, str(primary["tar_gz_name"]))

    report: dict[str, object] = {
        "version": VERSION,
        "target": TARGET,
        "source_date_epoch": EPOCH,
        "entry_count": len(entries),
        **primary,
        **sig_info,
    }

    if verify_repro:
        tmp_a = Path(tempfile.mkdtemp(prefix="mn-repro-a-"))
        tmp_b = Path(tempfile.mkdtemp(prefix="mn-repro-b-"))
        try:
            a = stage_bundle(tmp_a, entries)
            b = stage_bundle(tmp_b, entries)
            equal = (
                a["tar_gz_sha256"] == b["tar_gz_sha256"]
                and a["zip_sha256"] == b["zip_sha256"]
                and a["tar_gz_sha256"] == primary["tar_gz_sha256"]
            )
            report["build_a_tar_gz_sha256"] = a["tar_gz_sha256"]
            report["build_b_tar_gz_sha256"] = b["tar_gz_sha256"]
            report["build_a_zip_sha256"] = a["zip_sha256"]
            report["build_b_zip_sha256"] = b["zip_sha256"]
            report["equal"] = equal
            out_rep = ROOT / "benchmarks" / "v1_release_reproducibility.json"
            out_rep.parent.mkdir(parents=True, exist_ok=True)
            out_rep.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            if not equal:
                raise SystemExit("REPRODUCIBILITY FAILED: build_A != build_B")
        finally:
            shutil.rmtree(tmp_a, ignore_errors=True)
            shutil.rmtree(tmp_b, ignore_errors=True)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
