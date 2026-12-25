//! Golden v1.0.0 language conformance runner.
//! Executes every positive `.mn` test in `tests/conformance_v1/` through BOTH
//! `--backend interpreter` and `--backend vm`, asserting identical output matching `.expected`.
//! Executes every `neg_*.mn` test asserting non-zero exit and expected `E_*` error code.
use std::fs;
use std::path::PathBuf;
use std::process::Command;

#[test]
fn conformance_v1_golden_suite() {
    let mn = env!("CARGO_BIN_EXE_mn");
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/conformance_v1");
    let mut files: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("read tests/conformance_v1")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "mn"))
        .collect();
    files.sort();
    assert!(
        files.len() >= 26,
        "expected >=26 conformance tests, got {}",
        files.len()
    );

    let mut pos_count = 0usize;
    let mut neg_count = 0usize;
    for path in files {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if name.starts_with("neg_") {
            let src = fs::read_to_string(&path).unwrap();
            let expect = src
                .lines()
                .find_map(|l| l.strip_prefix("// EXPECT_ERR:"))
                .map(str::trim)
                .unwrap_or("E_");
            for backend in ["interpreter", "vm"] {
                let out = Command::new(mn)
                    .args(["run", path.to_str().unwrap(), "--backend", backend])
                    .output()
                    .unwrap();
                assert!(
                    !out.status.success(),
                    "{name} ({backend}) unexpectedly succeeded: stdout={}",
                    String::from_utf8_lossy(&out.stdout)
                );
                let err = String::from_utf8_lossy(&out.stderr);
                assert!(
                    err.contains(expect),
                    "{name} ({backend}) missing '{expect}' in stderr:\n{err}"
                );
            }
            neg_count += 1;
        } else {
            let expected = fs::read_to_string(path.with_extension("expected")).unwrap();
            for backend in ["interpreter", "vm"] {
                let out = Command::new(mn)
                    .args(["run", path.to_str().unwrap(), "--backend", backend])
                    .output()
                    .unwrap();
                assert!(
                    out.status.success(),
                    "{name} ({backend}) failed:\nstderr={}",
                    String::from_utf8_lossy(&out.stderr)
                );
                let actual = String::from_utf8_lossy(&out.stdout);
                assert_eq!(actual, expected, "{name} ({backend}) stdout mismatch");
            }
            pos_count += 1;
        }
    }
    eprintln!("conformance_v1: {pos_count} positive + {neg_count} negative passed on both interpreter & VM");
}
