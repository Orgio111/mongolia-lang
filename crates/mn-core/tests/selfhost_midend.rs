use mn_core::{
    engine::{self, machine::Executable, BootstrapBudget},
    frontend::project::Sources,
};
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_selfhost_test(driver: &str) -> (mn_core::frontend::Program, Sources) {
    let root = repo_root();
    let src_dir = root.join("selfhost/src");
    let mut sources = Sources::default();
    let prog = sources
        .parse(driver.to_owned(), |module| {
            let rel = format!("{}.mn", module.replace("::", "/"));
            let path = if module.starts_with("std::") {
                root.join(&rel)
            } else {
                src_dir.join(&rel)
            };
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
        })
        .unwrap();
    (prog, sources)
}

#[test]
fn selfhost_midend_mir_opt_mnvm_and_mnbc_cross_exec() {
    let driver = r#"
import std::collections as c;
import std::io as io;
import std::string as s;
import arena as a;
import parser as p;
import sema as sm;
import mir_ssa as mr;
import opt as op;
import bytecode as bc;
import mnvm as vm;

fn run_case(src: string, emit_file: string) -> Vec<i64> {
    let ast = p::parse_source_only(a::str_to_bytes(src));
    if p::ast_is_err(ast) {
        return c::vector([-1, a::gi(ast, 0)]);
    }
    let chk = sm::check_program(ast);
    if a::gi(chk, 0) != 0 {
        return c::vector([-2, a::gi(chk, 0)]);
    }
    let raw_mir = mr::lower_program(ast);
    let mir = op::optimize_mir(raw_mir);
    if s::bytes(emit_file) > 0 {
        let mnbc = bc::emit_mnbc(mir);
        let vr = bc::verify_mnbc(mnbc);
        if vr != 0 {
            return c::vector([-3, vr]);
        }
        let ok = io::write_file(emit_file, mnbc);
        if !ok {
            return c::vector([-4, 0]);
        }
    }
    return vm::run_mir_full(mir, c::byte_vec(), 2000000, 128, false, false);
}

fn print_out(res: Vec<i64>) {
    print(a::gi(res, 0));
    let n = a::gi(res, 4);
    let mut bs: Vec<u8> = c::byte_vec();
    let mut i = 0;
    while i < n {
        bs = c::push(bs, a::gi(res, 5 + i));
        i = i + 1;
    }
    if n > 0 {
        print(s::from_bytes(bs));
    }
}

fn main() {
    // 1. Recursion + arithmetic + constant folding -> also emit MNBC for Stage 0 cross-exec!
    let r1 = run_case(
        "fn fib(n: i64) -> i64 { if n <= 1 { return n; } return fib(n - 1) + fib(n - 2); } fn main() { let x = 2 + 3 * 4; print(x); print(fib(10)); }",
        "selfhost_test_fib.mnbc"
    );
    print_out(r1);

    // 2. While + for with continue
    let r2 = run_case(
        "import std::collections as c; fn main() { let xs = c::range(6); let mut acc = 0; for x in xs { if x == 2 { continue; } acc = acc + x; } print(acc); }",
        ""
    );
    print_out(r2);

    // 3. Short-circuit && and || must NOT trigger div0
    let r3 = run_case(
        "fn main() { let z = 0; if z != 0 && (10 / z) > 1 { print(1); } else { print(11); } if z == 0 || (10 / z) > 1 { print(22); } else { print(2); } }",
        ""
    );
    print_out(r3);

    // 4. Byte-content string equality with duplicate string literals
    let r4 = run_case(
        "import std::collections as c; import std::string as s; fn main() { let a = \"hi\"; let mut b: Vec<u8> = c::byte_vec(); b = c::push(b, 104); b = c::push(b, 105); let c2 = s::from_bytes(b); print(a == c2); print(a != c2); print(\"x\" == \"y\"); }",
        ""
    );
    print_out(r4);

    // 5. Immutable Vec/Map/Set/Option/Result
    let r5 = run_case(
        "import std::collections as c; import std::error as e; fn main() { let v0 = c::vector([10, 20]); let v1 = c::set_at(v0, 0, 99); let v2 = c::append(v1, c::vector([30])); print(e::unwrap_or(c::get(v0, 0), -1)); print(e::unwrap_or(c::get(v1, 0), -1)); print(c::len(v2)); let m0 = c::put(c::str_map(), \"k\", 7); print(e::unwrap_or(c::lookup(m0, \"k\"), -1)); let s0 = c::insert(c::set(), 42); print(c::contains(s0, 42)); }",
        ""
    );
    print_out(r5);

    // 6. Tensor matmul + sum + transpose
    let r6 = run_case(
        "import std::tensor as t; fn main() { let A = [[1.0, 2.0], [3.0, 4.0]]; let B = [[2.0, 0.0], [1.0, 2.0]]; let C = A @ B; print(t::sum(C)); print(t::rows(t::transpose(A))); }",
        ""
    );
    print_out(r6);

    // 7. Bilingual MN + match
    let r7 = run_case(
        "enum S<T> { L(T), R(T) } функц main() { хувьсагч s = S::R(7); хэвлэх(match s { L(a) => a + 1, R(b) => b * 3 }); }",
        ""
    );
    print_out(r7);

    // 8. Negative traps: div0 (2), overflow (1), index (3), assert (5)
    print(a::gi(run_case("fn main() { let z = 0; let y = 1 / z; print(y); }", ""), 0));
    print(a::gi(run_case("fn main() { let x = 9223372036854775807; let y = x + 1; }", ""), 0));
    print(a::gi(run_case("import std::collections as c; fn main() { let v = c::vector([1]); let w = c::set_at(v, 5, 2); print(w); }", ""), 0));
    print(a::gi(run_case("import std::core as core; fn main() { core::assert(false); }", ""), 0));

    // 9. Tracer + profiler smoke check
    let ast_p = p::parse_source_only(a::str_to_bytes("fn helper(x: i64) -> i64 { return x + 1; } fn main() { print(helper(5)); }"));
    let mir_p = op::optimize_mir(mr::lower_program(ast_p));
    let pr = vm::run_mir_full(mir_p, c::byte_vec(), 10000, 32, true, true);
    print(a::gi(pr, 0));
    print(a::gi(pr, 2) > 0);
    print(a::gi(pr, 3) == 2);

    // 10. Negative verify_mnbc checks (bad magic, truncated hdr, bad version, truncated body)
    print(bc::verify_mnbc(a::str_to_bytes("NOPE0123456789012345")));
    print(bc::verify_mnbc(c::bytes(c::vector([77, 78, 66, 67, 10, 0]))));
    print(bc::verify_mnbc(c::bytes(c::vector([77, 78, 66, 67, 99, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]))));
    print(bc::verify_mnbc(c::bytes(c::vector([77, 78, 66, 67, 10, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]))));
}
"#;
    let tmp = std::env::temp_dir().join(format!("mn-midend-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let (prog, sources) = load_selfhost_test(driver);
    let out =
        engine::run_bootstrap(&prog, &tmp, &[], BootstrapBudget::default()).unwrap_or_else(|e| {
            if let Some((m, src, loc)) = sources.locate(&e) {
                let start = loc.span.start.min(src.len());
                let end = loc.span.end.min(src.len());
                let line = src[..start].bytes().filter(|&b| b == b'\n').count() + 1;
                panic!(
                    "runtime error {} ({}) in {m}:{line}: {:?}",
                    e.code,
                    e.detail,
                    &src[start..end]
                );
            }
            panic!("runtime error: {e:?}");
        });
    let expected = [
        "0", "14", "55", "", "0", "13", "", "0", "11", "22", "", "0", "true", "false", "false", "",
        "0", "10", "99", "3", "7", "true", "", "0", "26", "2", "", "0", "21", "", "2", "1", "3",
        "5", "0", "true", "true", "1", "1", "1", "2",
    ];
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines, expected, "full output:\n{out}");

    // Cross-execute emitted MNBC binary with Stage 0 Executable::decode & run!
    let mnbc_bytes = std::fs::read(tmp.join("selfhost_test_fib.mnbc")).unwrap();
    let exe = Executable::decode(&mnbc_bytes).expect("Stage 0 decode of selfhost MNBC");
    let s0_out = exe.run().expect("Stage 0 run of selfhost MNBC");
    assert_eq!(s0_out, "14\n55\n");

    let _ = std::fs::remove_dir_all(&tmp);
}
