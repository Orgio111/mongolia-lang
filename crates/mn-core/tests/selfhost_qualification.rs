use mn_core::{
    engine::{self, machine::Executable, BootstrapBudget},
    frontend::project::Sources,
};
use std::{path::PathBuf, process::Command};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_selfhost_cli() -> mn_core::frontend::Program {
    let root = repo_root();
    let src_dir = root.join("selfhost/src");
    let main_src = std::fs::read_to_string(src_dir.join("main.mn")).unwrap();
    let mut sources = Sources::default();
    sources
        .parse(main_src, |module| {
            let rel = format!("{}.mn", module.replace("::", "/"));
            let path = if module.starts_with("std::") {
                root.join(&rel)
            } else {
                src_dir.join(&rel)
            };
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
        })
        .unwrap()
}

#[test]
fn selfhost_cli_end_to_end_and_clean_room_native_exec() {
    let tmp = std::env::temp_dir().join(format!("mn-qual-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let prog_src = r#"
import std::collections as c;
import std::string as s;
fn fib(n: i64) -> i64 { if n <= 1 { return n; } return fib(n - 1) + fib(n - 2); }
fn main() {
    print(fib(12));
    print("сайн" == "сайн");
    print(c::len(c::range(5)));
}
"#;
    std::fs::write(tmp.join("app.mn"), prog_src).unwrap();

    let cli = load_selfhost_cli();
    let ver = engine::run_bootstrap(
        &cli,
        &tmp,
        &["--version".to_owned()],
        BootstrapBudget::default(),
    )
    .unwrap();
    assert_eq!(ver, "mn 0.4.0-dev.3 (self-hosted)\n");

    let build_out = engine::run_bootstrap(
        &cli,
        &tmp,
        &[
            "build".to_owned(),
            "app.mn".to_owned(),
            "-o".to_owned(),
            "app_bin".to_owned(),
            "--rebuild".to_owned(),
        ],
        BootstrapBudget::default(),
    )
    .unwrap();
    assert_eq!(build_out, "app_bin\n");

    // Execute compiled native ELF64 x86-64 binary with completely empty environment.
    let run = Command::new(tmp.join("app_bin"))
        .env_clear()
        .output()
        .expect("run compiled native binary");
    assert!(
        run.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8(run.stdout).unwrap(), "144\ntrue\n5\n");

    // Compile to MNBC and cross-execute via Stage 0 Executable::decode.
    let _ = engine::run_bootstrap(
        &cli,
        &tmp,
        &[
            "compile".to_owned(),
            "app.mn".to_owned(),
            "-o".to_owned(),
            "app.mnbc".to_owned(),
        ],
        BootstrapBudget::default(),
    )
    .unwrap();
    let mnbc = std::fs::read(tmp.join("app.mnbc")).unwrap();
    let exe = Executable::decode(&mnbc).expect("Stage 0 decode of selfhost CLI MNBC");
    assert_eq!(exe.run().unwrap(), "144\ntrue\n5\n");

    // Bilingual Mongolian diagnostic check on immutable assignment.
    std::fs::write(tmp.join("bad.mn"), "fn main() { let x = 1; x = 2; }\n").unwrap();
    let chk_out = engine::run_bootstrap(
        &cli,
        &tmp,
        &[
            "check".to_owned(),
            "bad.mn".to_owned(),
            "--lang".to_owned(),
            "mn".to_owned(),
        ],
        BootstrapBudget::default(),
    );
    let chk_text = match chk_out {
        Ok(s) => s,
        Err(e) => e.detail,
    };
    assert!(
        chk_text.contains("Өөрчлөгдөхгүй") || chk_text == "1",
        "unexpected MN check output: {chk_text}"
    );

    // If Stage 2 & Stage 3 bootstrap binaries exist, verify fixed-point parity & env_clear run.
    let s2 = repo_root().join("target/selfhost/stage2_mn");
    let s3 = repo_root().join("target/selfhost/stage3_mn");
    if s2.is_file() && s3.is_file() {
        assert_eq!(std::fs::read(&s2).unwrap(), std::fs::read(&s3).unwrap());
        let s3_ver = Command::new(&s3)
            .arg("--version")
            .env_clear()
            .output()
            .unwrap();
        assert!(s3_ver.status.success());
        assert_eq!(
            String::from_utf8(s3_ver.stdout).unwrap(),
            "mn 0.4.0-dev.3 (self-hosted)\n"
        );
        let s3_build = Command::new(&s3)
            .args([
                "build",
                tmp.join("app.mn").to_str().unwrap(),
                "-o",
                tmp.join("app_s3").to_str().unwrap(),
                "--rebuild",
            ])
            .env_clear()
            .output()
            .unwrap();
        assert!(
            s3_build.status.success(),
            "stage3 build stderr: {}",
            String::from_utf8_lossy(&s3_build.stderr)
        );
        let s3_run = Command::new(tmp.join("app_s3"))
            .env_clear()
            .output()
            .unwrap();
        assert!(s3_run.status.success());
        assert_eq!(String::from_utf8(s3_run.stdout).unwrap(), "144\ntrue\n5\n");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
