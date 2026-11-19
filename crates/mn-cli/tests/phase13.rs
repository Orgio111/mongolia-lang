use std::{fs, path::Path, process::Command};
fn invoke(dir: &Path, args: &[&str]) -> (i32, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_mn"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    (
        o.status.code().unwrap(),
        String::from_utf8(o.stdout).unwrap(),
        String::from_utf8(o.stderr).unwrap(),
    )
}
#[test]
fn library_project_visibility_and_artifact() {
    let dir = std::env::temp_dir().join(format!("mn13-project-{}", std::process::id()));
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::create_dir(dir.join("tests")).unwrap();
    fs::write(dir.join("mn.toml"), "[package]\nname=\"demo\"").unwrap();
    fs::write(
        dir.join("src/lib.mn"),
        "module lib;pub fn answer()->i64{return 42;}fn hidden(){}",
    )
    .unwrap();
    assert_eq!(invoke(&dir, &["check", "."]).0, 0);
    assert_eq!(invoke(&dir, &["run", "."]).0, 2);
    fs::write(
        dir.join("tests/answer.mn"),
        "import lib;fn main(){print(lib::answer());}",
    )
    .unwrap();
    assert_eq!(invoke(&dir, &["test", "."]).1, "42\n");
    fs::write(
        dir.join("src/main.mn"),
        "import lib;fn main(){print(lib::answer());}",
    )
    .unwrap();
    assert_eq!(invoke(&dir, &["build", "."]).0, 0);
    assert_eq!(invoke(&dir, &["verify", "src/main.mnbc"]).0, 0);
    assert_eq!(invoke(&dir, &["exec", "src/main.mnbc"]).1, "42\n");
    fs::write(
        dir.join("src/main.mn"),
        "import lib;fn main(){lib::hidden();}",
    )
    .unwrap();
    let (code, out, err) = invoke(&dir, &["run", ".", "--lang", "mn"]);
    assert_eq!(code, 1);
    assert!(out.is_empty());
    assert!(err.contains("E_PRIVATE"));
    fs::write(
        dir.join("tests/answer.mn"),
        "import std::core;fn main(){core::assert(false);}",
    )
    .unwrap();
    assert_eq!(invoke(&dir, &["test", "."]).0, 1);
    fs::remove_dir_all(dir).unwrap();
}
#[cfg(unix)]
#[test]
fn module_import_disallows_symlinks() {
    use std::os::unix::fs::symlink;
    let dir = std::env::temp_dir().join(format!("mn13-link-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("main.mn"), "import link;fn main(){}").unwrap();
    fs::write(dir.join("sibling.mn"), "pub fn f(){}").unwrap();
    symlink(dir.join("sibling.mn"), dir.join("link.mn")).unwrap();
    let (code, _, err) = invoke(&dir, &["check", "main.mn"]);
    assert_eq!(code, 1);
    assert!(err.contains("E_MODULE"));
    fs::remove_dir_all(dir).unwrap();
}
