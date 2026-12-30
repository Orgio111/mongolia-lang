"""Phase 6 supply chain security regression tests (F01-F04, VXN-104)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/release"))
sys.path.insert(0, str(ROOT / "scripts/security"))

import check_sbom  # noqa: E402
import release_provenance  # noqa: E402
import scan_secrets  # noqa: E402


class SupplyChainTests(unittest.TestCase):
    def test_sbom_valid_and_includes_universal_crates(self) -> None:
        lock_bytes = (ROOT / "Cargo.lock").read_bytes()
        sbom = json.loads((ROOT / "release/SBOM.spdx.json").read_text(encoding="utf-8"))
        self.assertEqual(check_sbom.differences(lock_bytes, sbom), [])
        names = {p["name"] for p in sbom["packages"]}
        for required in ("mn-cache", "mn-ffi", "mn-verify"):
            self.assertIn(required, names)
        complete_path = ROOT / "release/SBOM-complete.spdx.json"
        if complete_path.is_file():
            self.assertEqual(check_sbom.check_complete_sbom(ROOT, complete_path), [])

    def test_tampered_sbom_checksum_rejected(self) -> None:
        lock_bytes = (ROOT / "Cargo.lock").read_bytes()
        sbom = json.loads((ROOT / "release/SBOM.spdx.json").read_text(encoding="utf-8"))
        for p in sbom["packages"]:
            if p.get("checksums"):
                orig = p["checksums"][0]["checksumValue"]
                flipped = ("0" if orig[0] != "0" else "1") + orig[1:]
                p["checksums"][0]["checksumValue"] = flipped
                break
        errs = check_sbom.differences(lock_bytes, sbom)
        self.assertTrue(any("digest mismatch" in e for e in errs), errs)

    def test_secret_scanner_detects_synthetic_token_and_masks_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            synthetic = "ghp_" + ("A" * 36)
            (root / "leak.txt").write_text(f"token = {synthetic}\n", encoding="utf-8")
            findings, _ = scan_secrets.scan_working_tree(root)
            self.assertTrue(any(f["rule"] == "github_pat" for f in findings), findings)
            report = scan_secrets.render_report(findings, 1, [], 0, False)
            self.assertNotIn(synthetic, report)

            clean_dir = root / "clean"
            clean_dir.mkdir()
            (clean_dir / "ok.txt").write_text("hello world\n", encoding="utf-8")
            clean_findings, _ = scan_secrets.scan_working_tree(clean_dir)
            self.assertEqual(clean_findings, [])

    def test_ed25519_sign_verify_and_tamper_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            priv, pub = d / "k.pem", d / "k.pub"
            art, sig = d / "artifact.tar.gz", d / "artifact.sig"
            art.write_bytes(b"mongolia-lang-release-bytes")
            release_provenance.generate_keypair(priv, pub)
            release_provenance.sign_file(art, priv, sig)
            self.assertTrue(release_provenance.verify_file(art, pub, sig))
            # Flip 1 byte.
            tampered = bytearray(art.read_bytes())
            tampered[0] ^= 0x01
            art.write_bytes(bytes(tampered))
            self.assertFalse(release_provenance.verify_file(art, pub, sig))

    def test_reproducible_archive_identical_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            src = d / "src"
            src.mkdir()
            (src / "b.txt").write_text("beta\n", encoding="utf-8")
            (src / "a.txt").write_text("alpha\n", encoding="utf-8")
            h1 = release_provenance.build_reproducible_archive(src, d / "one.tar.gz", 1700000000)
            h2 = release_provenance.build_reproducible_archive(src, d / "two.tar.gz", 1700000000)
            self.assertEqual(h1, h2)

    def test_slsa_provenance_binds_archive_and_sbom_and_rejects_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            src = d / "src"
            src.mkdir()
            (src / "main.mn").write_text("fn main() {}\n", encoding="utf-8")
            arch = d / "release.tar.gz"
            sbom = d / "SBOM.spdx.json"
            prov_path = d / "provenance.json"
            sbom.write_text('{"spdxVersion":"SPDX-2.3"}\n', encoding="utf-8")
            release_provenance.build_reproducible_archive(src, arch, 1700000000)
            prov = release_provenance.build_provenance(arch, sbom, "deadbeef")
            prov_path.write_text(json.dumps(prov), encoding="utf-8")
            ok, msg = release_provenance.verify_provenance(prov_path, arch, sbom)
            self.assertTrue(ok, msg)
            sbom.write_text('{"spdxVersion":"SPDX-2.3","tampered":true}\n', encoding="utf-8")
            ok2, _ = release_provenance.verify_provenance(prov_path, arch, sbom)
            self.assertFalse(ok2)


if __name__ == "__main__":
    unittest.main()
