//! Phase 5f integration tests: mn pkg, mn lint, mn doc, mn bench, mn profile,
//! mn release (Ed25519 keygen/sign/verify/tamper + SPDX/CycloneDX/SLSA), and DWARF .debug_line.
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn mn_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mn")
}

fn tmp(label: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("mn-eco-test-{}-{label}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn pkg_cli_signed_publish_verify_and_build() {
    let root = tmp("pkg");
    let reg = root.join("reg");
    let lib = root.join("mylib");
    let app = root.join("myapp");
    let key_prefix = root.join("relkey");

    let kg = Command::new(mn_bin())
        .args(["release", "keygen", "--out", key_prefix.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        kg.status.success(),
        "{}",
        String::from_utf8_lossy(&kg.stderr)
    );
    let key_file = format!("{}.key", key_prefix.display());
    let pub_file = format!("{}.pub", key_prefix.display());

    assert!(Command::new(mn_bin())
        .args(["pkg", "init", lib.to_str().unwrap(), "--name", "mylib"])
        .status()
        .unwrap()
        .success());
    fs::write(
        lib.join("src/lib.mn"),
        "module mylib;\npub fn k() -> i64 { return 9; }\n",
    )
    .unwrap();
    let pub_out = Command::new(mn_bin())
        .args([
            "pkg",
            "publish",
            "--dir",
            lib.to_str().unwrap(),
            "--local",
            reg.to_str().unwrap(),
            "--sign",
            &key_file,
        ])
        .output()
        .unwrap();
    assert!(
        pub_out.status.success(),
        "{}",
        String::from_utf8_lossy(&pub_out.stderr)
    );
    assert!(String::from_utf8_lossy(&pub_out.stdout).contains("signed=true"));

    assert!(Command::new(mn_bin())
        .args(["pkg", "init", app.to_str().unwrap(), "--name", "myapp"])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(mn_bin())
        .args([
            "pkg",
            "add",
            "mylib",
            "--dir",
            app.to_str().unwrap(),
            "--version",
            "^0.1.0",
            "--registry",
            reg.to_str().unwrap()
        ])
        .status()
        .unwrap()
        .success());
    fs::write(
        app.join("src/main.mn"),
        "import mylib as m;\nfn main() { print(m::k()); }\n",
    )
    .unwrap();
    assert!(Command::new(mn_bin())
        .args(["pkg", "update", "--dir", app.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    let ver = Command::new(mn_bin())
        .args([
            "pkg",
            "verify",
            "--dir",
            app.to_str().unwrap(),
            "--pubkey",
            &pub_file,
        ])
        .output()
        .unwrap();
    assert!(
        ver.status.success(),
        "{}",
        String::from_utf8_lossy(&ver.stderr)
    );
    assert!(String::from_utf8_lossy(&ver.stdout).contains("VERIFIED"));
    assert!(Command::new(mn_bin())
        .args(["pkg", "build", "--dir", app.to_str().unwrap()])
        .status()
        .unwrap()
        .success());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn lint_doc_bench_profile_release_sbom_and_dwarf() {
    let root = tmp("sdk");
    let src = root.join("sample.mn");
    fs::write(
        &src,
        "/// Adds two numbers.\nfn add(a: i64, b: i64) -> i64 {\n    let unused: i64 = 1;\n    return a + b;\n}\nfn main() {\n    print(add(20, 22));\n}\n",
    )
    .unwrap();

    // mn lint --json (valid program with unused var warning)
    let lint = Command::new(mn_bin())
        .args(["lint", src.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(
        lint.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&lint.stdout),
        String::from_utf8_lossy(&lint.stderr)
    );
    let ls = String::from_utf8_lossy(&lint.stdout);
    assert!(
        ls.contains("\"ok\":true") && ls.contains("W_UNUSED_VAR"),
        "lint={ls}"
    );

    // mn lint catches unreachable statement
    let unreach = root.join("unreach.mn");
    fs::write(&unreach, "fn main() { return; print(1); }\n").unwrap();
    let ul = Command::new(mn_bin())
        .args(["lint", unreach.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(!ul.status.success() && String::from_utf8_lossy(&ul.stdout).contains("E_UNREACHABLE"));

    // mn doc (md + html)
    let md_out = root.join("API.md");
    let html_out = root.join("index.html");
    assert!(Command::new(mn_bin())
        .args([
            "doc",
            src.to_str().unwrap(),
            "--format",
            "md",
            "-o",
            md_out.to_str().unwrap()
        ])
        .status()
        .unwrap()
        .success());
    assert!(fs::read_to_string(&md_out)
        .unwrap()
        .contains("Adds two numbers."));
    assert!(Command::new(mn_bin())
        .args([
            "doc",
            src.to_str().unwrap(),
            "--format",
            "html",
            "-o",
            html_out.to_str().unwrap()
        ])
        .status()
        .unwrap()
        .success());
    assert!(fs::read_to_string(&html_out).unwrap().contains("<section>"));

    // mn bench & mn profile
    let bench = Command::new(mn_bin())
        .args(["bench", src.to_str().unwrap(), "--iters", "5", "--json"])
        .output()
        .unwrap();
    assert!(
        bench.status.success(),
        "{}",
        String::from_utf8_lossy(&bench.stderr)
    );
    assert!(String::from_utf8_lossy(&bench.stdout).contains("\"ops_per_sec\""));

    let prof = Command::new(mn_bin())
        .args(["profile", src.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(
        prof.status.success(),
        "{}",
        String::from_utf8_lossy(&prof.stderr)
    );
    assert!(String::from_utf8_lossy(&prof.stdout).contains("\"compile_mnbc_us\""));

    // mn release keygen / sign / verify / tamper + SBOMs
    let kp = root.join("rk");
    assert!(Command::new(mn_bin())
        .args(["release", "keygen", "--out", kp.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    let payload = root.join("artifact.bin");
    fs::write(&payload, b"mongolia-release-payload").unwrap();
    let sig = root.join("artifact.bin.sig");
    assert!(Command::new(mn_bin())
        .args([
            "release",
            "sign",
            payload.to_str().unwrap(),
            "--key",
            &format!("{}.key", kp.display()),
            "--out",
            sig.to_str().unwrap()
        ])
        .status()
        .unwrap()
        .success());
    let ok = Command::new(mn_bin())
        .args([
            "release",
            "verify",
            payload.to_str().unwrap(),
            "--sig",
            sig.to_str().unwrap(),
            "--pubkey",
            &format!("{}.pub", kp.display()),
        ])
        .output()
        .unwrap();
    assert!(ok.status.success() && String::from_utf8_lossy(&ok.stdout).contains("VERIFIED"));
    fs::write(&payload, b"tampered-payload").unwrap();
    let bad = Command::new(mn_bin())
        .args([
            "release",
            "verify",
            payload.to_str().unwrap(),
            "--sig",
            sig.to_str().unwrap(),
            "--pubkey",
            &format!("{}.pub", kp.display()),
        ])
        .output()
        .unwrap();
    assert!(!bad.status.success());

    let ws_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    for (fmt, marker) in [
        ("spdx", "SPDX-2.3"),
        ("cyclonedx", "CycloneDX"),
        ("slsa", "https://slsa.dev/provenance/v1"),
    ] {
        let out = Command::new(mn_bin())
            .current_dir(&ws_root)
            .args(["release", "sbom", "--format", fmt])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "sbom {fmt}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            String::from_utf8_lossy(&out.stdout).contains(marker),
            "missing {marker}"
        );
    }

    // DWARF .debug_line check via mn build --release -g + readelf
    let dbg_src = root.join("dbg.mn");
    fs::write(
        &dbg_src,
        "fn main() {\n    let x: i64 = 42;\n    print(x);\n}\n",
    )
    .unwrap();
    let dbg_bin = root.join("dbg_bin");
    let b = Command::new(mn_bin())
        .args([
            "build",
            dbg_src.to_str().unwrap(),
            "--release",
            "-g",
            "-o",
            dbg_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        b.status.success(),
        "aot -g failed: {}",
        String::from_utf8_lossy(&b.stderr)
    );
    let rd = Command::new("readelf")
        .args(["--debug-dump=decodedline", dbg_bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        rd.status.success(),
        "readelf failed: {}",
        String::from_utf8_lossy(&rd.stderr)
    );
    let dl = String::from_utf8_lossy(&rd.stdout);
    assert!(
        dl.contains("dbg.mn"),
        "DWARF .debug_line missing dbg.mn:\n{dl}"
    );

    let _ = fs::remove_dir_all(&root);
}
