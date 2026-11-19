use std::{
    fs,
    path::Path,
    process::{Command, Output},
};
fn cli(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mn"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap()
}
#[test]
fn artifact_lifecycle() {
    let dir = std::env::temp_dir().join(format!("mn-recovery-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("x.mn"), "функц main(){хэвлэх(6*7);}").unwrap();
    for flags in [
        &[][..],
        &["--backend", "vm"],
        &["--backend", "vm", "--no-opt"],
        &["--backend", "interpreter"],
    ] {
        let mut a = vec!["run", "x.mn"];
        a.extend(flags);
        let r = cli(&dir, &a);
        assert!(r.status.success());
        assert_eq!(r.stdout, b"42\n");
    }
    assert!(cli(&dir, &["compile", "x.mn"]).status.success());
    let b = fs::read(dir.join("x.mnbc")).unwrap();
    assert_eq!(cli(&dir, &["compile", "x.mn"]).status.code(), Some(2));
    assert_eq!(fs::read(dir.join("x.mnbc")).unwrap(), b);
    fs::remove_file(dir.join("x.mn")).unwrap();
    assert!(cli(&dir, &["verify", "x.mnbc"]).status.success());
    assert!(String::from_utf8(cli(&dir, &["disasm", "x.mnbc"]).stdout)
        .unwrap()
        .contains("EnterConst"));
    assert_eq!(cli(&dir, &["exec", "x.mnbc"]).stdout, b"42\n");
    fs::write(dir.join("bad.mnbc"), &b[..b.len() - 1]).unwrap();
    for cmd in ["exec", "verify", "disasm"] {
        let r = cli(&dir, &[cmd, "bad.mnbc", "--lang", "mn"]);
        assert_eq!(r.status.code(), Some(1));
        assert!(r.stdout.is_empty());
        assert!(String::from_utf8(r.stderr).unwrap().contains("E_BYTECODE"));
    }
    fs::remove_dir_all(dir).unwrap();
}
