use std::{
    fs,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};
static NEXT: AtomicUsize = AtomicUsize::new(0);
fn invoke(bytes: &[u8], command: &str, lang: &str) -> Output {
    let path = std::env::temp_dir().join(format!(
        "mn-{}-{}.mn",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&path, bytes).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_mn"))
        .args([command, path.to_str().unwrap(), "--lang", lang])
        .output()
        .unwrap();
    fs::remove_file(path).unwrap();
    out
}
#[test]
fn acceptance_a_b_c_e() {
    for (source,expected) in [
        ("fn main(){let A=[[1.0,2.0],[3.0,4.0]];let B=[[5.0,6.0],[7.0,8.0]];print(A@B);}","[[19.0, 22.0], [43.0, 50.0]]\n"),
        ("функц main(){хувьсагч А=[[1.0,2.0],[3.0,4.0]];хувьсагч Б=[[5.0,6.0],[7.0,8.0]];хэвлэх(А@Б);}","[[19.0, 22.0], [43.0, 50.0]]\n"),
        ("функц main(){let a=10;хувьсагч b=20;print(a+b);}","30\n"),
        ("fn add(a:i64,b:i64)->i64{return a+b;} функц main(){хэвлэх(add(12,30));}","42\n")
    ] {let out=invoke(source.as_bytes(),"run","en");assert!(out.status.success(),"{:?}",out);assert_eq!(String::from_utf8(out.stdout).unwrap(),expected);}
}
#[test]
fn shape_error_prevents_output() {
    let s=b"fn main(){print(99);let A=[[1.0,2.0,3.0],[4.0,5.0,6.0]];let B=[[1.0,2.0],[3.0,4.0]];print(A@B);}";
    let source = std::str::from_utf8(s).unwrap();
    let start = source.find("A@B").unwrap();
    let marker = format!("{}^^^", " ".repeat(start));
    for (lang, reason) in [
        ("en", "inner dimensions 3 and 2 are incompatible"),
        ("mn", "дотоод хэмжээсүүд 3 ба 2 хоорондоо тохирохгүй"),
    ] {
        for command in ["check", "run"] {
            let out = invoke(s, command, lang);
            assert_eq!(out.status.code(), Some(1));
            assert!(out.stdout.is_empty());
            let diagnostic = String::from_utf8(out.stderr).unwrap();
            assert!(diagnostic.contains("[2, 3] @ [2, 2]"));
            assert!(diagnostic.contains("E_SHAPE") && diagnostic.contains(reason));
            assert!(diagnostic.lines().any(|line| line == marker));
        }
    }
}
#[test]
fn invalid_utf8() {
    let o = invoke(&[255, 254], "check", "en");
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8(o.stderr).unwrap().contains("E_UTF8"));
}
#[test]
fn validation_is_not_execution() {
    let o = invoke(b"fn main(){print(1/0);}", "check", "en");
    assert!(o.status.success());
    assert!(o.stdout.is_empty());
    let o = invoke(b"fn main(){print(1/0);}", "run", "en");
    assert_eq!(o.status.code(), Some(1));
}
#[test]
fn unsupported_command() {
    let o = Command::new(env!("CARGO_BIN_EXE_mn"))
        .args(["build", "--target", "cuda"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8(o.stderr).unwrap().contains("Unsupported"));
}
#[test]
fn init_preserves_existing_files() {
    let dir = std::env::temp_dir().join(format!("mn-init-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let first = Command::new(env!("CARGO_BIN_EXE_mn"))
        .arg("init")
        .arg(&dir)
        .output()
        .unwrap();
    assert!(first.status.success());
    let before = fs::read(dir.join("main.mn")).unwrap();
    let second = Command::new(env!("CARGO_BIN_EXE_mn"))
        .arg("init")
        .arg(&dir)
        .output()
        .unwrap();
    assert_eq!(second.status.code(), Some(2));
    assert_eq!(fs::read(dir.join("main.mn")).unwrap(), before);
    fs::remove_dir_all(dir).unwrap();
}
#[test]
fn negative_programs() {
    for source in [
        "fn main(){print(x);}",
        "fn main(){let x=1;let x=2;}",
        "fn main(){let x=[[1.0],[2.0,3.0]];}",
        "fn main(){let x:Tensor<f64,[1,2]>=[[1.0]];}",
        "fn main(){print(1);",
        "fn f(x:i64){} fn main(){f();}",
        "fn main(){print(9223372036854775807+1);}",
    ] {
        let o = invoke(source.as_bytes(), "run", "en");
        assert_eq!(o.status.code(), Some(1), "{source}");
        assert!(o.stdout.is_empty());
    }
}

#[test]
fn input_errors_report_the_byte_offset_and_limit_in_mongolian() {
    let bad_encoding = invoke(&[b'f', b'n', 0xff], "check", "mn");
    assert_eq!(bad_encoding.status.code(), Some(1));
    assert!(bad_encoding.stdout.is_empty());
    assert!(String::from_utf8(bad_encoding.stderr)
        .unwrap()
        .contains("E_UTF8: 2-р байтаас"));
    let too_large = invoke(&vec![b' '; 1_048_577], "run", "mn");
    assert_eq!(too_large.status.code(), Some(1));
    assert!(too_large.stdout.is_empty());
    assert!(String::from_utf8(too_large.stderr)
        .unwrap()
        .contains("E_LIMIT: Эх кодын хэмжээ"));
}

#[cfg(unix)]
#[test]
fn utf8_program_loads_from_a_non_utf8_path() {
    use std::{ffi::OsString, os::unix::ffi::OsStringExt};
    let mut name = format!("mn-path-{}-", std::process::id()).into_bytes();
    name.extend_from_slice(b"\xff.mn");
    let path = std::env::temp_dir().join(OsString::from_vec(name));
    fs::write(&path, "функц main(){хэвлэх(42);}").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_mn"))
        .arg("run")
        .arg(&path)
        .output()
        .unwrap();
    fs::remove_file(path).unwrap();
    assert!(out.status.success());
    assert_eq!(out.stdout, b"42\n");
}

#[cfg(unix)]
#[test]
fn init_refuses_dangling_source_without_creating_manifest() {
    let dir = std::env::temp_dir().join(format!("mn-dangling-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let source = dir.join("main.mn");
    std::os::unix::fs::symlink("absent.mn", &source).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_mn"))
        .arg("init")
        .arg(&dir)
        .output()
        .unwrap();
    let partial_manifest = dir.join("mn.toml").exists();
    let preserved = fs::read_link(&source).unwrap() == std::path::Path::new("absent.mn");
    fs::remove_dir_all(dir).unwrap();
    assert_eq!(result.status.code(), Some(2));
    assert!(result.stdout.is_empty());
    assert!(preserved);
    assert!(!partial_manifest, "failed init left mn.toml behind");
}

#[test]
fn init_rejects_unknown_options_without_creating_a_directory() {
    let dir = std::env::temp_dir().join(format!("mn-init-options-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_mn"))
        .args(["init", "--unknown"])
        .current_dir(&dir)
        .output()
        .unwrap();
    let empty = fs::read_dir(&dir).unwrap().next().is_none();
    fs::remove_dir_all(dir).unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(empty);
}

#[test]
fn diagnostic_excerpt_keeps_control_characters_inert() {
    // A CR in a comment and a tab before the error each occupy one source column.
    let source = "fn main(){/*\r*/\tprint(үлмэдэх);}";
    for lang in ["en", "mn"] {
        let out = invoke(source.as_bytes(), "check", lang);
        assert_eq!(out.status.code(), Some(1));
        let message = String::from_utf8(out.stderr).unwrap();
        assert!(!message.contains(['\r', '\t']));
        let column = source.split_once("үлмэдэх").unwrap().0.chars().count();
        assert!(message
            .lines()
            .any(|l| l == format!("{}{}", " ".repeat(column), "^".repeat(7))));
    }
}

#[test]
fn long_unicode_diagnostics_keep_real_column_and_bound_the_excerpt() {
    let prefix = format!("fn main(){{/*{}*/print(", "ө".repeat(4_000));
    let source = format!("{prefix}missing);}}");
    let out = invoke(source.as_bytes(), "check", "mn");
    let msg = String::from_utf8(out.stderr).unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(msg.contains(&format!("1:{}:", prefix.chars().count() + 1)));
    assert!(msg.contains("missing") && msg.len() < 1500);
}

#[test]
fn diagnostic_unicode_line_separator_is_inert() {
    let out = invoke(
        "fn main(){/*\u{2028}\u{2029}*/print(missing);}".as_bytes(),
        "check",
        "en",
    );
    let msg = String::from_utf8(out.stderr).unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(!msg.contains(['\u{2028}', '\u{2029}']));
}

#[test]
fn partial_utf8_sequences_preserve_offset_and_exit_status() {
    for tail in [&[0xc2][..], &[0xe2, 0x82], &[0xf0, 0x9f, 0x98], &[0xff]] {
        let mut bytes = "функц main(){}".as_bytes().to_vec();
        let offset = bytes.len();
        bytes.extend_from_slice(tail);
        for lang in ["en", "mn"] {
            let out = invoke(bytes.as_slice(), "run", lang);
            assert_eq!(out.status.code(), Some(1));
            assert!(out.stdout.is_empty());
            let msg = String::from_utf8(out.stderr).unwrap();
            assert!(msg.contains("E_UTF8") && msg.contains(&offset.to_string()));
        }
    }
}

#[test]
fn repl_persists_multiline_defs_and_lets_bilingual() {
    use std::io::Write;
    use std::process::Stdio;
    let mut child = Command::new(env!("CARGO_BIN_EXE_mn"))
        .arg("repl")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let script = "\
fn sq(x: i64) -> i64 {
    return x * x;
}
struct Pair { a: i64, b: i64 }
let base: i64 = 7;
sq(base)
функц нэмэх(x: бүхэл64, y: бүхэл64) -> бүхэл64 {
    буцаах x + y;
}
хувьсагч z: бүхэл64 = 5;
нэмэх(sq(z), base)
.quit
";
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(script.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        !stderr.contains("E_MAIN"),
        "unexpected E_MAIN in REPL stderr: {stderr}"
    );
    assert!(
        !stderr.contains("E_NAME"),
        "unexpected E_NAME in REPL stderr: {stderr}"
    );
    assert_eq!(stdout, "49\n32\n");
}

#[test]
fn mnmf_files_pass_inspect_and_are_rejected_as_source() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let data_dir = root.join("data");
    let mut count = 0usize;
    for entry in fs::read_dir(&data_dir).unwrap() {
        let path = entry.unwrap().path();
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if ext == "mnmf" || ext == "mn" {
            let inspect = Command::new(env!("CARGO_BIN_EXE_mn"))
                .args(["ai", "inspect", path.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(
                inspect.status.success(),
                "MNMF inspect failed for {}: {}",
                path.display(),
                String::from_utf8_lossy(&inspect.stderr)
            );
            let run = Command::new(env!("CARGO_BIN_EXE_mn"))
                .args(["check", path.to_str().unwrap()])
                .output()
                .unwrap();
            assert_eq!(run.status.code(), Some(1), "{}", path.display());
            let err = String::from_utf8(run.stderr).unwrap();
            assert!(
                err.contains("E_BINARY_MODEL"),
                "expected E_BINARY_MODEL for {}: {err}",
                path.display()
            );
            count += 1;
        }
    }
    assert!(
        count >= 3,
        "expected at least 3 valid MNMF files in data/, found {count}"
    );
}

#[test]
fn unified_mn_ai_subcommands_end_to_end() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let dir = std::env::temp_dir().join(format!("mn-ai-cli-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let corpus = root.join("data/tiny_test.txt");
    let tf_ckpt = dir.join("tf.mnmf");
    let nano_ckpt = dir.join("nano.mnmf");
    let quant_out = dir.join("nano_q.mnmf");
    let distill_data = dir.join("distill.txt");
    let distill_out = dir.join("distill.mnmf");
    fs::write(&distill_data, "01010\n1111\n").unwrap();

    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_mn"))
            .args(args)
            .output()
            .unwrap()
    };

    let t = run(&[
        "ai",
        "train",
        "--model",
        "transformer",
        "--data",
        corpus.to_str().unwrap(),
        "--steps",
        "8",
        "--out",
        tf_ckpt.to_str().unwrap(),
    ]);
    assert!(
        t.status.success(),
        "train failed: {}",
        String::from_utf8_lossy(&t.stderr)
    );
    assert!(String::from_utf8_lossy(&t.stdout).contains("model=transformer"));

    let e = run(&[
        "ai",
        "eval",
        tf_ckpt.to_str().unwrap(),
        corpus.to_str().unwrap(),
    ]);
    assert!(
        e.status.success(),
        "eval failed: {}",
        String::from_utf8_lossy(&e.stderr)
    );
    assert!(String::from_utf8_lossy(&e.stdout).contains("loss="));

    let g = run(&[
        "ai",
        "infer",
        tf_ckpt.to_str().unwrap(),
        "he",
        "--bytes",
        "4",
    ]);
    assert!(
        g.status.success(),
        "infer failed: {}",
        String::from_utf8_lossy(&g.stderr)
    );
    assert!(!g.stdout.is_empty());

    let nt = run(&[
        "ai",
        "nexus-train",
        corpus.to_str().unwrap(),
        nano_ckpt.to_str().unwrap(),
        "--steps",
        "1",
    ]);
    assert!(
        nt.status.success(),
        "nexus train failed: {}",
        String::from_utf8_lossy(&nt.stderr)
    );

    let q = run(&[
        "ai",
        "quantize",
        nano_ckpt.to_str().unwrap(),
        quant_out.to_str().unwrap(),
        "--scheme",
        "int8",
    ]);
    assert!(
        q.status.success(),
        "quantize failed: {}",
        String::from_utf8_lossy(&q.stderr)
    );

    let d = run(&[
        "ai",
        "distill",
        "train",
        distill_data.to_str().unwrap(),
        "2",
        distill_out.to_str().unwrap(),
    ]);
    assert!(
        d.status.success(),
        "distill failed: {}",
        String::from_utf8_lossy(&d.stderr)
    );

    let b = run(&["ai", "bench", "--json"]);
    assert!(
        b.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&b.stderr)
    );
    let bs = String::from_utf8_lossy(&b.stdout);
    assert!(
        bs.contains("gemm_64_simd_ms") && bs.contains("bitnet_compression_vs_fp32"),
        "{bs}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn unified_phase6_ecosystem_cli_end_to_end() {
    use std::io::Write;
    use std::process::Stdio;

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let dir = std::env::temp_dir().join(format!("mn-phase6-cli-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let run_in = |cwd: &std::path::Path, args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_mn"))
            .current_dir(cwd)
            .args(args)
            .output()
            .unwrap()
    };

    // 1. mn pkg init / add / lock / tree / verify / audit / keygen / sign / verify-sig (+ tamper fail)
    let app = dir.join("app");
    let lib = app.join("vendor/mlib");
    fs::create_dir_all(lib.join("src")).unwrap();
    fs::write(
        lib.join("mn.toml"),
        "[package]\nname = \"mlib\"\nversion = \"1.2.0\"\n",
    )
    .unwrap();
    fs::write(
        lib.join("src/lib.mn"),
        "/// Add two ints\npub fn add2(a: i64, b: i64) -> i64 { return a + b; }\n",
    )
    .unwrap();

    assert!(run_in(&dir, &["pkg", "init", app.to_str().unwrap()])
        .status
        .success());
    assert!(run_in(
        &app,
        &["pkg", "add", "mlib@^1.0.0", "--path", "vendor/mlib"]
    )
    .status
    .success());
    assert!(run_in(&app, &["pkg", "lock"]).status.success());
    let tree = run_in(&app, &["pkg", "tree"]);
    assert!(tree.status.success() && String::from_utf8_lossy(&tree.stdout).contains("mlib v1.2.0"));
    assert!(run_in(&app, &["pkg", "verify"]).status.success());
    assert!(run_in(&app, &["pkg", "audit"]).status.success());

    let key_prefix = dir.join("release_ed25519");
    let kg = run_in(
        &dir,
        &[
            "pkg",
            "keygen",
            "--out",
            key_prefix.to_str().unwrap(),
            "--seed",
            "test-seed",
        ],
    );
    assert!(
        kg.status.success(),
        "{}",
        String::from_utf8_lossy(&kg.stderr)
    );
    let target_file = app.join("src/main.mn");
    let sig_file = dir.join("main.mn.sig");
    assert!(run_in(
        &dir,
        &[
            "pkg",
            "sign",
            target_file.to_str().unwrap(),
            "--key",
            key_prefix.with_extension("key").to_str().unwrap(),
            "--out",
            sig_file.to_str().unwrap(),
        ]
    )
    .status
    .success());
    assert!(run_in(
        &dir,
        &[
            "pkg",
            "verify-sig",
            target_file.to_str().unwrap(),
            "--sig",
            sig_file.to_str().unwrap(),
            "--pubkey",
            key_prefix.with_extension("pub").to_str().unwrap(),
        ]
    )
    .status
    .success());
    // 1-byte tamper must fail verification.
    let orig = fs::read(&target_file).unwrap();
    let mut tampered = orig.clone();
    tampered[0] ^= 0x01;
    fs::write(&target_file, &tampered).unwrap();
    assert_eq!(
        run_in(
            &dir,
            &[
                "pkg",
                "verify-sig",
                target_file.to_str().unwrap(),
                "--sig",
                sig_file.to_str().unwrap(),
                "--pubkey",
                key_prefix.with_extension("pub").to_str().unwrap(),
            ]
        )
        .status
        .code(),
        Some(1)
    );
    fs::write(&target_file, &orig).unwrap();

    // 2. mn lint (text + json)
    let lint_file = dir.join("lint_sample.mn");
    fs::write(
        &lint_file,
        "pub fn helper() {\n    let unused_x: i64 = 1;  \n}\n",
    )
    .unwrap();
    let lint_t = run_in(&dir, &["lint", lint_file.to_str().unwrap()]);
    assert!(lint_t.status.success());
    assert!(String::from_utf8_lossy(&lint_t.stdout).contains("L_UNUSED_VAR"));
    let lint_j = run_in(
        &dir,
        &["lint", lint_file.to_str().unwrap(), "--format=json"],
    );
    assert!(lint_j.status.success());
    assert!(String::from_utf8_lossy(&lint_j.stdout)
        .trim()
        .starts_with('['));

    // 3. mn doc (md + html)
    let doc_out = dir.join("docs_out");
    let doc_md = run_in(
        &dir,
        &[
            "doc",
            lib.to_str().unwrap(),
            "--format=md",
            "-o",
            doc_out.to_str().unwrap(),
        ],
    );
    assert!(doc_md.status.success());
    assert!(fs::read_to_string(doc_out.join("API.md"))
        .unwrap()
        .contains("Add two ints"));
    let doc_html = run_in(
        &dir,
        &[
            "doc",
            lib.to_str().unwrap(),
            "--format=html",
            "-o",
            doc_out.to_str().unwrap(),
        ],
    );
    assert!(doc_html.status.success());
    assert!(fs::read_to_string(doc_out.join("index.html"))
        .unwrap()
        .contains("<!DOCTYPE html>"));

    // 4. mn lsp --help
    assert!(run_in(&dir, &["lsp", "--help"]).status.success());

    // 5. mn debug --dap JSON-RPC pipe
    let mut child = Command::new(env!("CARGO_BIN_EXE_mn"))
        .args(["debug", "--dap"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let frame = |s: &str| format!("Content-Length: {}\r\n\r\n{s}", s.len());
    let init = frame(
        r#"{"seq":1,"type":"request","command":"initialize","arguments":{"adapterID":"mn"}}"#,
    );
    let disc = frame(r#"{"seq":2,"type":"request","command":"disconnect"}"#);
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(init.as_bytes())
        .unwrap();
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(disc.as_bytes())
        .unwrap();
    let dap_out = child.wait_with_output().unwrap();
    assert!(
        dap_out.status.success(),
        "{}",
        String::from_utf8_lossy(&dap_out.stderr)
    );
    let dap_txt = String::from_utf8_lossy(&dap_out.stdout);
    assert!(dap_txt.contains("supportsConfigurationDoneRequest") && dap_txt.contains("disconnect"));

    // 6. mn bench --runs 3 --format=json
    let bench_src = dir.join("b.mn");
    fs::write(&bench_src, "fn main() { print(2 + 2); }\n").unwrap();
    let bench = run_in(
        &dir,
        &[
            "bench",
            bench_src.to_str().unwrap(),
            "--runs",
            "3",
            "--backend",
            "vm",
            "--format=json",
        ],
    );
    assert!(
        bench.status.success(),
        "{}",
        String::from_utf8_lossy(&bench.stderr)
    );
    assert!(String::from_utf8_lossy(&bench.stdout).contains("\"median_ms\""));

    // 7. mn sbom --verify and --cyclonedx
    let cdx = dir.join("sbom.cdx.json");
    let sbom = run_in(
        root,
        &["sbom", "--verify", "--cyclonedx", cdx.to_str().unwrap()],
    );
    assert!(
        sbom.status.success(),
        "{}",
        String::from_utf8_lossy(&sbom.stderr)
    );
    assert!(String::from_utf8_lossy(&sbom.stdout).contains("SBOM OK:"));
    assert!(fs::read_to_string(&cdx).unwrap().contains("\"CycloneDX\""));

    let _ = fs::remove_dir_all(&dir);
}
