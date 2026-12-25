use mn_core::{
    engine::{self, machine::Executable, BootstrapBudget},
    frontend::{project::Sources, Program},
};
use std::os::unix::fs::PermissionsExt;

fn parse(source: &str) -> Program {
    let mut sources = Sources::default();
    sources
        .parse(source.to_owned(), |_| Err("unexpected module".into()))
        .unwrap()
}

fn parity(source: &str, expected: &str) {
    let program = parse(source);
    let checked = engine::validate(&program).unwrap();
    assert_eq!(checked.run().unwrap(), expected, "interpreter");
    let mir = checked.mir().unwrap();
    for optimize in [false, true] {
        let exe = mir.compile(optimize).unwrap();
        assert_eq!(exe.run().unwrap(), expected, "vm optimize={optimize}");
        let bytes = exe.encode().unwrap();
        assert_eq!(&bytes[..6], b"MNBC\x12\x00", "expected MNBC 18 header");
        let decoded = Executable::decode(&bytes).unwrap();
        assert_eq!(
            decoded.run().unwrap(),
            expected,
            "decoded vm optimize={optimize}"
        );
    }
}

fn rejected(source: &str, code: &str) {
    let program = parse(source);
    let checked = engine::validate(&program).unwrap();
    assert_eq!(checked.run().unwrap_err().code, code, "interpreter");
    let exe = checked.mir().unwrap().compile(true).unwrap();
    assert_eq!(exe.run().unwrap_err().code, code, "vm");
}

#[test]
fn mnbc18_vec_and_bytes_primitives_parity() {
    parity(
        "import std::collections as c; fn main() { let mut v = c::vector([10, 20, 30]); v = c::set_at(v, 1, 99); v = c::append(v, c::vector([40, 50])); print(v); print(c::slice(v, 1, 4)); let mut b: Vec<u8> = c::bytes(c::vector([65, 66])); b = c::set_at(b, 0, 67); b = c::append(b, c::bytes(c::vector([68, 69]))); print(b); print(c::slice(b, 1, 3)); }",
        "[10, 99, 30, 40, 50]\n[99, 30, 40]\n[67, 66, 68, 69]\n[66, 68]\n",
    );
}

#[test]
fn mnbc18_cow_preserves_immutability_on_alias() {
    parity(
        "import std::collections as c; fn main() { let a = c::vector([1, 2]); let mut b = a; b = c::push(b, 3); b = c::set_at(b, 0, 9); let c1 = b; b = c::append(b, c::vector([4])); print(a); print(c1); print(b); let mut self_app = c::vector([7, 8]); self_app = c::append(self_app, self_app); print(self_app); }",
        "[1, 2]\n[9, 2, 3]\n[9, 2, 3, 4]\n[7, 8, 7, 8]\n",
    );
}

#[test]
fn mnbc18_negative_bounds_and_version_guard() {
    rejected(
        "import std::collections as c; fn main() { let v = c::vector([1, 2]); print(c::set_at(v, 2, 5)); }",
        "E_INDEX",
    );
    rejected(
        "import std::collections as c; fn main() { let v = c::vector([1, 2]); print(c::slice(v, 2, 1)); }",
        "E_INDEX",
    );
    rejected(
        "import std::collections as c; fn main() { let b: Vec<u8> = c::byte_vec(); let b2 = c::push(b, 1); print(c::set_at(b2, 0, 256)); }",
        "E_TYPE",
    );
    let program = parse("import std::collections as c; fn main() { let v = c::vector([1]); print(c::set_at(v, 0, 2)); }");
    let mut raw = engine::validate(&program)
        .unwrap()
        .mir()
        .unwrap()
        .compile(true)
        .unwrap()
        .encode()
        .unwrap();
    assert_eq!(&raw[..6], b"MNBC\x12\x00");
    raw[4] = 17;
    assert!(Executable::decode(&raw).is_err());
}

#[test]
fn mnbc18_time_and_random_parity() {
    let program = parse(
        "import std::time as t; import std::random as r; fn main() { let a = t::now_ns(); let b = t::now_ns(); let ms = t::now_ms(); let e = r::os_entropy(); print(b >= a); print(ms > 0); print(e == e); }",
    );
    let checked = engine::validate(&program).unwrap();
    assert_eq!(checked.run().unwrap(), "true\ntrue\ntrue\n");
    let exe = checked.mir().unwrap().compile(true).unwrap();
    let encoded = exe.encode().unwrap();
    assert_eq!(&encoded[..6], b"MNBC\x12\x00");
    assert_eq!(
        Executable::decode(&encoded).unwrap().run().unwrap(),
        "true\ntrue\ntrue\n"
    );
}

#[test]
fn u14_stdlib_modules_compile_and_run() {
    let source = r#"
import std::core as core;
import std::math as math;
import std::device as dev;
import std::random as rnd;
import std::serialization as ser;
import std::sync as sync;
import std::net as net;
import std::collections as c;
import std::string as s;
fn main() {
    print(core::clamp_i64(15, 0, 10));
    print(core::abs_i64(-7));
    print(math::pow_i64(2, 10));
    print(math::gcd_i64(48, 18));
    print(dev::cpu_cores() > 0);
    let s1 = rnd::next_seed(42);
    print(rnd::range_i64(s1, 10, 20) >= 10);
    let buf = ser::put_u32_le(c::byte_vec(), 305419896);
    print(ser::get_u32_le(buf, 0));
    let j = ser::put_json_escaped(c::byte_vec(), "a\"b");
    print(s::from_bytes(j));
    let mut ctr = sync::counter_new(5);
    ctr = sync::counter_fetch_add(ctr, 3);
    print(sync::counter_get(ctr));
    let mut l = sync::latch_new(1);
    l = sync::latch_count_down(l);
    print(sync::latch_is_ready(l));
    let ip = net::pack_ipv4(127, 0, 0, 1);
    print(net::ipv4_octet(ip, 0));
    print(net::valid_port(8080));
    print(net::has_http_scheme("https://mongolia.mn"));
}
"#;
    let expected = "10\n7\n1024\n6\ntrue\ntrue\n305419896\n\"a\\\"b\"\n8\ntrue\n127\ntrue\ntrue\n";
    let program = parse(source);
    let checked = engine::validate(&program).unwrap();
    assert_eq!(checked.run().unwrap(), expected);
    assert_eq!(
        checked.mir().unwrap().compile(true).unwrap().run().unwrap(),
        expected
    );
}

#[test]
fn bootstrap_fs_multilevel_elf_mode_and_cow_scaling() {
    let dir = std::env::temp_dir().join(format!("mn-boot-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let source = r#"
import std::fs as fs;
import std::io as io;
import std::collections as c;
import std::error as e;
fn main() {
    print(fs::ensure_dir("sub/dir"));
    let elf: Vec<u8> = c::bytes(c::vector([127, 69, 76, 70, 2, 1, 1, 0]));
    print(io::write_file("sub/dir/prog", elf));
    print(fs::file_exists("sub/dir/prog"));
    print(c::len(io::read_file("sub/dir/prog")));
    let mut big: Vec<i64> = c::vector([]);
    let mut i = 0;
    while i < 50000 {
        big = c::push(big, i);
        i = i + 1;
    }
    big = c::set_at(big, 49999, 123456);
    print(c::len(big));
    print(e::unwrap_or(c::get(big, 49999), -1));
    print(fs::remove_file("sub/dir/prog"));
    print(fs::file_exists("sub/dir/prog"));
}
"#;
    let program = parse(source);
    let out = engine::run_bootstrap(&program, &dir, &[], BootstrapBudget::default()).unwrap();
    assert_eq!(out, "true\ntrue\ntrue\n8\n50000\n123456\ntrue\nfalse\n");

    // Verify ELF mode 0o755 was applied.
    let source_elf = r#"
import std::io as io;
import std::collections as c;
fn main() {
    let elf: Vec<u8> = c::bytes(c::vector([127, 69, 76, 70, 2, 1, 1, 0]));
    print(io::write_file("sub/dir/bin", elf));
}
"#;
    engine::run_bootstrap(&parse(source_elf), &dir, &[], BootstrapBudget::default()).unwrap();
    let mode = std::fs::metadata(dir.join("sub/dir/bin"))
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o755, "ELF output must be executable");

    // Path traversal must remain rejected under bootstrap.
    let escape = r#"
import std::io as io;
fn main() { print(io::read_file("../secret")); }
"#;
    assert_eq!(
        engine::run_bootstrap(&parse(escape), &dir, &[], BootstrapBudget::default())
            .unwrap_err()
            .code,
        "E_IO"
    );
    // Dot-only / slash-only mkdir paths must be rejected consistently.
    for bad in [".", "///"] {
        let mk = format!("import std::fs as fs; fn main() {{ print(fs::ensure_dir(\"{bad}\")); }}");
        assert_eq!(
            engine::run_bootstrap(&parse(&mk), &dir, &[], BootstrapBudget::default())
                .unwrap_err()
                .code,
            "E_IO",
            "expected E_IO for mkdir({bad})"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stdlib_edge_cases_parity() {
    let source = r#"
import std::random as rnd;
import std::math as math;
import std::serialization as ser;
import std::net as net;
import std::collections as c;
import std::string as s;
fn main() {
    let s0 = rnd::next_seed(0);
    let sm = rnd::next_seed(2147483647);
    let smin = rnd::next_seed(-9223372036854775807 - 1);
    let sbig = rnd::next_seed(10000000000);
    print(s0 > 0 && s0 < 2147483647);
    print(sm > 0 && sm < 2147483647);
    print(smin > 0 && smin < 2147483647);
    print(sbig > 0 && sbig < 2147483647);
    print(s0 == sm);

    let g1 = math::gcd_i64(-9223372036854775807 - 1, 8);
    let g2 = math::gcd_i64(-12, 18);
    print(g1);
    print(g2);

    let sin_err = math::abs_f64(math::sin_approx(10.0) - (-0.5440211108893698));
    let cos_err = math::abs_f64(math::cos_approx(10.0) - (-0.8390715290764524));
    print(sin_err < 0.00001);
    print(cos_err < 0.00001);

    let mut buf: Vec<u8> = c::byte_vec();
    buf = ser::put_u32_le(buf, -1);
    buf = ser::put_u32_le(buf, 4294967297);
    print(ser::get_u32_le(buf, 0));
    print(ser::get_u32_le(buf, 4));
    let ctrl = s::from_bytes(c::bytes(c::vector([1, 8, 12])));
    print(s::from_bytes(ser::put_json_escaped(c::byte_vec(), ctrl)));

    let good_http = c::bytes(c::vector([72, 84, 84, 80, 47, 49, 46, 49, 32, 50, 48, 48]));
    let bad_http = c::bytes(c::vector([72, 84, 84, 80, 47, 88, 88, 88, 88, 50, 48, 48]));
    print(net::http_status_code(good_http));
    print(net::http_status_code(bad_http));
    print(net::ipv4_octet(-1, 0));
    print(net::ipv4_octet(16777216, 4));
}
"#;
    parity(
        source,
        "true\ntrue\ntrue\ntrue\ntrue\n8\n6\ntrue\ntrue\n4294967295\n1\n\"\\u0001\\b\\f\"\n200\n-1\n255\n0\n",
    );
}
