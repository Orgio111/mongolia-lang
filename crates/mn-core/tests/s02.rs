use mn_core::{
    engine::{self, machine::Executable},
    frontend::{lex, project::Sources, Error, Program, TokenKind},
};
use std::sync::OnceLock;

fn lexer_source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../bootstrap/mn/lexer.mn"
        ))
        .unwrap()
    })
}

fn parse_source(source: &str) -> Result<Program, Error> {
    let mut sources = Sources::default();
    sources.parse(source.to_owned(), |_| {
        Err("unexpected external module".into())
    })
}

fn parity(source: &str, expected: &str) {
    let program = parse_source(source).unwrap();
    let checked = engine::validate(&program).unwrap();
    assert_eq!(checked.run().unwrap(), expected, "reference runtime");

    let mir = checked.mir().unwrap();
    for optimize in [false, true] {
        let executable = mir.compile(optimize).unwrap();
        assert_eq!(executable.run().unwrap(), expected, "optimize={optimize}");
        let encoded = executable.encode().unwrap();
        assert_eq!(
            Executable::decode(&encoded).unwrap().run().unwrap(),
            expected,
            "round trip optimize={optimize}"
        );
    }
}

fn rejected(source: &str, code: &str) {
    match parse_source(source) {
        Ok(program) => match engine::validate(&program) {
            Ok(checked) => {
                let err = checked.run().unwrap_err();
                assert_eq!(err.code, code, "runtime");
            }
            Err(err) => assert_eq!(err.code, code, "validate"),
        },
        Err(err) => assert_eq!(err.code, code, "parse"),
    }
}

fn prog(expr: &str) -> String {
    format!("fn chk() -> bool {{ return {expr}; }} fn main() {{ print(chk()); }}")
}

#[test]
fn ordering_operators() {
    parity(&prog("1 <= 2 && 2 <= 2 && !(3 <= 2)"), "true\n");
    parity(&prog("3 >= 2 && 3 > 2 && !(2 > 2) && !(2 >= 3)"), "true\n");
    parity(
        "fn chk() -> bool { return 1.5 <= 1.5 && 2.5 > 1.0 && 0.5 != 0.25; } fn main() { print(chk()); }",
        "true\n",
    );
    parity(
        &prog("u8(200) <= u8(200) && u8(100) > u8(50) && i32(5) != i32(6)"),
        "true\n",
    );
    parity(&prog("1 < 2 && 2 > 1"), "true\n");
}

#[test]
fn inequality_and_logic() {
    parity(
        &prog("1 != 2 && !(1 != 1) && \"a\" != \"b\" && true != false"),
        "true\n",
    );
    parity(&prog("(true && false) || (false || true)"), "true\n");
    parity(&prog("!!true && !false"), "true\n");
    parity(&prog("1 + 2 <= 3 == true && !false"), "true\n");
}

#[test]
fn ordering_rejected() {
    rejected(&prog("\"a\" <= \"b\""), "E_TYPE");
    rejected(&prog("true < false"), "E_TYPE");
    rejected(&prog("1 < 2.0"), "E_TYPE");
    rejected(&prog("!1"), "E_TYPE");
    rejected(&prog("1 && true"), "E_TYPE");
}

#[test]
fn while_with_le() {
    parity(
        "fn main() { let mut i = 0; let mut s = 0; while i <= 2 { s = s + i; i = i + 1; } print(s); }",
        "3\n",
    );
}

#[test]
fn option_result_sugar() {
    parity(
        "import std::error as e; fn main() { let a = Some(42); let b = None; let c = Ok(7); let d = Err(9); print(e::unwrap_or(a, 0)); print(e::unwrap_or(b, 1)); print(e::is_some(a)); print(e::is_some(b)); print(e::is_ok(c)); print(e::is_ok(d)); print(e::code(c)); print(e::code(d)); }",
        "42\n1\ntrue\nfalse\ntrue\nfalse\nNone\nSome(9)\n",
    );
}

#[test]
fn full_path_builtins() {
    parity(
        "fn main() { print(std::collections::len(std::collections::vector([1,2,3]))); }",
        "3\n",
    );
    parity(
        "fn main() { print(std::collections::sum(std::collections::push(std::collections::vector([1,2]), 3))); }",
        "6\n",
    );
}

#[test]
fn string_key_map() {
    parity(
        "import std::collections as c; import std::error as e; fn main() { let m: Map<string,i64> = c::put(c::put(c::str_map(), \"b\", 2), \"a\", 1); print(m); print(c::len(m)); print(e::unwrap_or(c::lookup(m, \"a\"), 0)); print(e::unwrap_or(c::lookup(m, \"zz\"), 9)); }",
        "{\"a\": 1, \"b\": 2}\n2\n1\n9\n",
    );
}

#[test]
fn string_key_map_rejects_int_key() {
    rejected(
        "import std::collections as c; fn main() { let m: Map<string,i64> = c::put(c::str_map(), \"a\", 1); print(c::lookup(m, 3)); }",
        "E_TYPE",
    );
}

#[test]
fn byte_vector() {
    parity(
        "import std::collections as c; import std::error as e; fn main() { let b: Vec<u8> = c::push(c::push(c::byte_vec(), 104), 105); print(b); print(c::len(b)); print(e::unwrap_or(c::get(b, 0), 0)); }",
        "[104, 105]\n2\n104\n",
    );
}

#[test]
fn byte_vector_rejects_out_of_range() {
    rejected(
        "import std::collections as c; fn main() { print(c::bytes(c::vector([300]))); }",
        "E_TYPE",
    );
}

#[test]
fn match_trailing_comma() {
    parity(
        "enum Side<T>{L(T),R(T)} fn hl(x:i64)->i64{return x+1;} fn hr(x:i64)->i64{return x+2;} fn main(){let s=Side::R(10);print(match s{L(n)=>hl(n),R(k)=>hr(k),});}",
        "12\n",
    );
}

#[test]
fn match_duplicate_arm_rejected() {
    rejected(
        "enum Side<T>{L(T),R(T)} fn hl(x:i64)->i64{return x+1;} fn hr(x:i64)->i64{return x+2;} fn main(){let s=Side::R(10);print(match s{R(n)=>hl(n),R(k)=>hr(k)});}",
        "E_EXHAUSTIVE",
    );
}

#[test]
fn full_path_string_builtin() {
    parity(
        "fn main() { print(std::string::byte_at(\"hi\", 0)); print(std::string::byte_at(\"hi\", 5)); }",
        "Some(104)\nNone\n",
    );
}

#[test]
fn byte_push_rejects_out_of_range() {
    rejected(
        "import std::collections as c; fn main() { print(c::push(c::byte_vec(), 300)); }",
        "E_TYPE",
    );
    rejected(
        "import std::collections as c; fn main() { print(c::push(c::byte_vec(), -1)); }",
        "E_TYPE",
    );
}

fn rust_encoded(source: &str) -> Result<Vec<i64>, String> {
    let tokens = lex(source).map_err(|e| e.code)?;
    let mut out = Vec::new();
    for token in &tokens {
        let (kind, payload): (i64, Vec<u8>) = match &token.kind {
            TokenKind::Word(s) => (0, s.as_bytes().to_vec()),
            TokenKind::Number(s) => (1, s.as_bytes().to_vec()),
            TokenKind::Str(s) => (2, s.as_bytes().to_vec()),
            TokenKind::Symbol(ch) => (3, vec![u8::try_from(*ch).map_err(|_| "non-ascii symbol")?]),
            TokenKind::Arrow => (4, Vec::new()),
            TokenKind::Pipe => (6, Vec::new()),
            TokenKind::Eof => (5, Vec::new()),
        };
        out.push(kind);
        out.push(token.span.start as i64);
        out.push(token.span.end as i64);
        out.push(payload.len() as i64);
        out.extend(payload.iter().map(|b| i64::from(*b)));
    }
    Ok(out)
}

fn mn_lexed(source: &str) -> Vec<i64> {
    let bytes: Vec<i64> = source.bytes().map(i64::from).collect();
    let driver = format!(
        "fn main() {{ print(lex(c::bytes(c::vector([{}])))); }}",
        bytes
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(",")
    );
    let program = parse_source(&format!("{}{driver}", lexer_source())).unwrap();
    let checked = engine::validate(&program).unwrap();
    let output = checked.run().unwrap().trim().to_string();
    output
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(", ")
        .map(|part| part.trim().parse::<i64>().unwrap())
        .collect()
}

#[test]
fn self_hosted_lexer_matches_rust() {
    for source in [
        "fn main() { print(1); }",
        "let x = 42; // hi\nprint(x);",
        "x <= 2 && y != 3 || !z",
        "\"a\\n b\"",
        "1.5 + 2.0",
        "a->b",
        "@<>!?",
        "",
        "/* block */ x",
        "x /* outer /* inner */ still */ y",
        "a/*b*/c",
    ] {
        assert_eq!(
            mn_lexed(source),
            rust_encoded(source).unwrap(),
            "{source:?}"
        );
    }
}

#[test]
fn self_hosted_lexer_error_cases() {
    assert_eq!(mn_lexed("1."), vec![6, 0, 2, 0]);
    assert_eq!(mn_lexed("\"open"), vec![6, 0, 5, 0]);
    assert_eq!(mn_lexed("#"), vec![6, 0, 1, 0]);
    assert_eq!(mn_lexed("\"a\\q\""), vec![6, 0, 4, 0]);
    assert_eq!(mn_lexed("/* open"), vec![6, 0, 7, 0]);
    assert_eq!(mn_lexed("x /* open"), vec![0, 0, 1, 1, 120, 6, 2, 9, 0]);
}

#[test]
fn else_if_chain() {
    parity(
        "fn f(x:i64)->i64{ if x == 1 { return 10; } else if x == 2 { return 20; } else { return 30; } } fn main(){ print(f(2)); print(f(9)); print(f(1)); }",
        "20\n30\n10\n",
    );
}

fn bootstrap_source(name: &str) -> String {
    let body = std::fs::read_to_string(format!(
        "{}/../../bootstrap/mn/{name}.mn",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    body.lines()
        .filter(|line| !line.trim_start().starts_with("import "))
        .collect::<Vec<_>>()
        .join("\n")
}

fn mn_run(source: &str) -> String {
    let program = parse_source(source).unwrap();
    engine::validate(&program).unwrap().run().unwrap()
}

fn pipeline_source(expr: &str) -> String {
    let bytes: Vec<i64> = expr.bytes().map(i64::from).collect();
    format!(
        "import std::collections as c; import std::error as e; {}{}{}fn main() {{ let src: Vec<u8> = c::bytes(c::vector([{}])); let rpn = parse_rpn(lex(src)); print(rpn); print(run_rpn(rpn)); }}",
        bootstrap_source("lexer"),
        bootstrap_source("parser"),
        bootstrap_source("vm"),
        bytes.iter().map(i64::to_string).collect::<Vec<_>>().join(",")
    )
}

#[test]
fn bootstrap_rpn_vm_pipeline() {
    assert_eq!(
        mn_run(&pipeline_source("1 + 2 * 3")),
        "[1, 2, 3, -3, -1]\n[7]\n"
    );
    assert_eq!(
        mn_run(&pipeline_source("(1 + 2) * (3 - 4)")),
        "[1, 2, -1, 3, 4, -2, -3]\n[-3]\n"
    );
    assert_eq!(
        mn_run(&pipeline_source("1 <= 2 && 2 < 3")),
        "[1, 2, -11, 2, 3, -10, -16]\n[1]\n"
    );
    assert_eq!(mn_run(&pipeline_source("-5 + 3")), "[5, -5, 3, -1]\n[-2]\n");
    // parse error and VM division by zero use the documented sentinels
    assert_eq!(mn_run(&pipeline_source("1 +")), "[-1]\n[-999999]\n");
    assert_eq!(mn_run(&pipeline_source("1 / 0")), "[1, 0, -4]\n[-999999]\n");
}

#[test]
fn bootstrap_symbol_table_demo() {
    let source = format!(
        "import std::collections as c; import std::error as e; {}fn main() {{ let s = declare_str(declare_str(c::str_map(), \"x\", 0), \"flag\", 1); print(s); print(lookup_ty(s, \"x\")); print(lookup_ty(s, \"nope\")); print(count(s)); }}",
        bootstrap_source("checker")
    );
    assert_eq!(mn_run(&source), "{\"flag\": 1, \"x\": 0}\n0\n-1\n2\n");
}

#[test]
fn bootstrap_c_emitter_compiles_and_matches_vm() {
    let source = format!(
        "import std::collections as c; import std::error as e; {}{}{}fn main() {{ let src: Vec<u8> = c::bytes(c::vector([40, 49, 32, 43, 32, 50, 41, 32, 42, 32, 51])); print(emit_c(parse_rpn(lex(src)))); }}",
        bootstrap_source("lexer"),
        bootstrap_source("parser"),
        bootstrap_source("c_emit")
    );
    let listing = mn_run(&source);
    let c_text: String = listing
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(", ")
        .map(|part| u8::try_from(part.trim().parse::<i64>().unwrap()).unwrap() as char)
        .collect();
    let dir = std::env::temp_dir().join("mn-s02-c-emit");
    std::fs::create_dir_all(&dir).unwrap();
    let c_path = dir.join("prog.c");
    std::fs::write(&c_path, &c_text).unwrap();
    let exe = dir.join("prog");
    std::process::Command::new("cc")
        .arg("-std=c11")
        .arg("-Wall")
        .arg("-Wextra")
        .arg(&c_path)
        .arg("-o")
        .arg(&exe)
        .status()
        .unwrap();
    let out = std::process::Command::new(&exe).output().unwrap();
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "9\n", "{c_text}");
}

fn temp_io_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("mn-s02-{name}"));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn io_read_write_roundtrip() {
    let dir = temp_io_dir("io");
    engine::set_host_directory(&dir);
    parity(
        "import std::io as io; import std::collections as c; fn main() { let data: Vec<u8> = c::bytes(c::vector([104, 105])); print(io::write_file(\"f.bin\", data)); let back = io::read_file(\"f.bin\"); print(back); }",
        "true\n[104, 105]\n",
    );
    assert_eq!(std::fs::read(dir.join("f.bin")).unwrap(), b"hi");
}

#[test]
fn io_rejects_path_traversal() {
    let dir = temp_io_dir("io-trav");
    engine::set_host_directory(&dir);
    rejected(
        "import std::io as io; fn main() { let d = io::read_file(\"../etc\"); print(d); }",
        "E_IO",
    );
    rejected(
        "import std::io as io; fn main() { let d = io::read_file(\"/etc/passwd\"); print(d); }",
        "E_IO",
    );
    rejected(
        "import std::io as io; fn main() { let d = io::read_file(\"missing.txt\"); print(d); }",
        "E_IO",
    );
}

#[test]
fn proc_args_joined() {
    let program =
        parse_source("import std::process as p; fn main() { print(p::args()); }").unwrap();
    let out = engine::run_with_args(&program, &["a.mn".into(), "--flag".into()]).unwrap();
    assert_eq!(out, "[97, 46, 109, 110, 10, 45, 45, 102, 108, 97, 103]\n");
    let out2 = engine::run_with_args(&program, &[]).unwrap();
    assert_eq!(out2, "[]\n");
}

#[test]
fn proc_exit_sentinel_preserves_output() {
    let program =
        parse_source("import std::process as p; fn main() { print(1); p::exit(7); print(2); }")
            .unwrap();
    // Interpreter path merges output on E_EXIT sentinel.
    let out = engine::validate(&program).unwrap().run().unwrap();
    assert_eq!(out, "1\n");
    // Direct apply_on sentinel carries the code.
    let err = engine::run_with_args(&program, &[]);
    assert_eq!(err.unwrap(), "1\n");
}

#[test]
fn generic_arg_not_eaten_by_comparison() {
    parity(
        "fn id<T>(x: T) -> T { return x; } fn main() { print(id<i64>(3) >= 3); }",
        "true\n",
    );
}

fn mir_pipeline_source(expr: &str) -> String {
    let bytes: Vec<i64> = expr.bytes().map(i64::from).collect();
    format!(
        "import std::collections as c; import std::error as e; {}{}{}{}fn main() {{ let src: Vec<u8> = c::bytes(c::vector([{}])); let p = compile_program(parse_program(lex(src))); print(p); print(run_bytecode(p)); }}",
        bootstrap_source("lexer"),
        bootstrap_source("ast"),
        bootstrap_source("checker"),
        bootstrap_source("mir"),
        bytes.iter().map(i64::to_string).collect::<Vec<_>>().join(",")
    )
}

#[test]
fn bootstrap_bytecode_vm_executes() {
    // factorial via recursion + explicit loop
    let out = mn_run(&mir_pipeline_source(
        "fn fact(n: i64) -> i64 { if n <= 1 { return 1; } return n * fact(n - 1); } fn main() { print(fact(5)); }",
    ));
    assert!(out.contains("-777"), "no marker: {out}");
    assert!(out.ends_with("[120]\n"), "fact(5)=120: {out}");
    // while loop sum
    let out2 = mn_run(&mir_pipeline_source(
        "fn main() { let mut s = 0; let mut i = 1; while i <= 10 { s = s + i; i = i + 1; } print(s); }",
    ));
    assert!(out2.ends_with("[55]\n"), "sum=55: {out2}");
    // if/else
    let out3 = mn_run(&mir_pipeline_source(
        "fn main() { if 2 < 1 { print(1); } else { print(2); } }",
    ));
    assert!(out3.ends_with("[2]\n"), "else=2: {out3}");
}

fn checker_pipeline_source(expr: &str) -> String {
    let bytes: Vec<i64> = expr.bytes().map(i64::from).collect();
    format!(
        "import std::collections as c; import std::error as e; {}{}{}fn main() {{ let src: Vec<u8> = c::bytes(c::vector([{}])); print(check_program(parse_program(lex(src)))); }}",
        bootstrap_source("lexer"),
        bootstrap_source("ast"),
        bootstrap_source("checker"),
        bytes.iter().map(i64::to_string).collect::<Vec<_>>().join(",")
    )
}

#[test]
fn bootstrap_checker_sentinels() {
    // ok program
    assert_eq!(
        mn_run(&checker_pipeline_source(
            "fn main() { let x = 1; print(x); }"
        )),
        "0\n"
    );
    // undefined variable
    assert_eq!(
        mn_run(&checker_pipeline_source("fn main() { print(nope); }")),
        "-1\n"
    );
    // undefined function
    assert_eq!(
        mn_run(&checker_pipeline_source("fn main() { print(missing(1)); }")),
        "-2\n"
    );
    // arity mismatch
    assert_eq!(
        mn_run(&checker_pipeline_source(
            "fn f(a: i64) -> i64 { return a; } fn main() { print(f(1, 2)); }"
        )),
        "-3\n"
    );
    // duplicate function
    assert_eq!(
        mn_run(&checker_pipeline_source("fn f() {} fn f() {} fn main() {}")),
        "-4\n"
    );
    // malformed AST
    assert_eq!(mn_run(&checker_pipeline_source("fn main( { ")), "-5\n");
}

fn ast_pipeline_source(expr: &str) -> String {
    let bytes: Vec<i64> = expr.bytes().map(i64::from).collect();
    format!(
        "import std::collections as c; import std::error as e; {}{}fn main() {{ let src: Vec<u8> = c::bytes(c::vector([{}])); print(parse_program(lex(src))); }}",
        bootstrap_source("lexer"),
        bootstrap_source("ast"),
        bytes.iter().map(i64::to_string).collect::<Vec<_>>().join(",")
    )
}

#[test]
fn bootstrap_ast_parser_encodings() {
    // Program[1, Fn(main,0 params,unit, Block[ Print(BinOp -1, Num 1, Num 2) ])]
    assert_eq!(
        mn_run(&ast_pipeline_source("fn main() { print(1 + 2); }")),
        "[116, 1, 115, 4, 109, 97, 105, 110, 0, 0, 120, 1, 113, 104, -1, 100, 1, 100, 2]\n"
    );
    // let mut + assignment
    assert_eq!(
        mn_run(&ast_pipeline_source("fn main() { let mut x = 5; x = x + 1; print(x); }")),
        "[116, 1, 115, 4, 109, 97, 105, 110, 0, 0, 120, 3, 108, 1, 120, 100, 5, 109, 1, 120, 104, -1, 102, 1, 120, 100, 1, 113, 102, 1, 120]\n"
    );
    // fn with param and return type
    assert_eq!(
        mn_run(&ast_pipeline_source("fn add(a: i64, b: i64) -> i64 { return a + b; } fn main() { print(add(1, 2)); }")),
        "[116, 2, 115, 3, 97, 100, 100, 2, 1, 97, 1, 98, 1, 120, 1, 112, 104, -1, 102, 1, 97, 102, 1, 98, 115, 4, 109, 97, 105, 110, 0, 0, 120, 1, 113, 103, 3, 97, 100, 100, 2, 100, 1, 100, 2]\n"
    );
    // if/while
    assert_eq!(
        mn_run(&ast_pipeline_source("fn main() { if 1 < 2 { print(1); } else { print(2); } while true { print(3); } }")),
        "[116, 1, 115, 4, 109, 97, 105, 110, 0, 0, 120, 2, 110, 104, -10, 100, 1, 100, 2, 120, 1, 113, 100, 1, 120, 1, 113, 100, 2, 111, 117, 1, 120, 1, 113, 100, 3]\n"
    );
    // error sentinel
    assert_eq!(mn_run(&ast_pipeline_source("fn main( { ")), "[-1]\n");
}
