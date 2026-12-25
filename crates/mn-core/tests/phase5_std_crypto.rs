//! Phase 5a/5b verification: std::crypto (SHA-256/512, HMAC-SHA256, RFC 8032 Ed25519)
//! and all new bilingual std modules across BOTH AST interpreter and MNBC 18 bytecode VM.
use mn_core::{
    engine::{self, machine::Executable},
    frontend::project::Sources,
};

fn run_both(src: &str) -> String {
    let mut sources = Sources::default();
    let program = sources
        .parse(src.to_owned(), |_| Err("unexpected file read".into()))
        .unwrap_or_else(|e| panic!("parse failed: {} {}\n{}", e.code, e.detail, src));
    let interp_out = engine::run(&program)
        .unwrap_or_else(|e| panic!("interpret failed: {} {}", e.code, e.detail));
    let image = engine::validate(&program)
        .and_then(|v| v.mir()?.compile(true))
        .unwrap_or_else(|e| panic!("compile failed: {} {}", e.code, e.detail));
    let bytes = image.encode().expect("encode mnbc 18");
    let decoded = Executable::decode(&bytes).expect("decode mnbc 18");
    let (vm_out, _) = decoded
        .execute(Default::default())
        .unwrap_or_else(|e| panic!("vm failed: {} {}", e.error.code, e.error.detail));
    assert_eq!(interp_out, vm_out, "AST interpreter != MNBC VM output");
    interp_out
}

#[test]
fn std_crypto_en_and_mn_parity_on_both_engines() {
    let en = r#"
import std::crypto as c;
fn main() {
    let h = c::hash_sha256("abc");
    let m = c::mac_sha256("Jefe", "what do ya want for nothing?");
    let sk = "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60";
    let pk = c::public_key(sk);
    let sig = c::sign(sk, "");
    print(h);
    print(m);
    print(pk);
    print(c::verify(pk, "", sig));
    print(c::verify(pk, "tampered", sig));
}
"#;
    let mn = r#"
импорт std::crypto гэж к;
функц main() {
    хувьсагч h = к::ша256("abc");
    хувьсагч m = к::хмак_ша256("Jefe", "what do ya want for nothing?");
    хувьсагч sk = "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60";
    хувьсагч pk = к::нийтийн_түлхүүр(sk);
    хувьсагч sig = к::гарын_үсэг_зурах(sk, "");
    хэвлэх(h);
    хэвлэх(m);
    хэвлэх(pk);
    хэвлэх(к::гарын_үсэг_шалгах(pk, "", sig));
    хэвлэх(к::гарын_үсэг_шалгах(pk, "tampered", sig));
}
"#;
    let out_en = run_both(en);
    let out_mn = run_both(mn);
    assert_eq!(out_en, out_mn);
    let expected = concat!(
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\n",
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843\n",
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a\n",
        "true\n",
        "false\n",
    );
    assert_eq!(out_en, expected);
}

#[test]
fn new_phase5_std_modules_work_on_both_engines() {
    let src = r#"
import std::collections::ring as ring;
import std::utf8 as u;
import std::path as p;
import std::thread as th;
import std::channel as ch;
import std::test as t;
fn main() {
    let mut rb = ring::new_ring(3);
    rb = ring::ring_push(rb, 10);
    rb = ring::ring_push(rb, 20);
    rb = ring::ring_push(rb, 30);
    rb = ring::ring_push(rb, 40);
    t::assert_eq_i64(ring::ring_len(rb), 3);
    t::assert_eq_i64(ring::ring_get(rb, 0), 20);
    t::assert_eq_i64(ring::ring_get(rb, 2), 40);

    t::assert_true(u::is_ascii("abc"));
    t::assert_true(!u::is_ascii("Сайн"));
    t::assert_eq_i64(u::char_count("Сайн"), 4);

    t::assert_true(p::is_abs("/usr/bin"));
    t::assert_str_eq(p::join("/usr", "bin"), "/usr/bin");
    t::assert_str_eq(p::join("/usr/", "bin"), "/usr/bin");

    t::assert_true(th::hardware_threads() >= 1);

    let c = ch::open();
    t::assert_true(ch::send_i64(c, 77));
    t::assert_eq_i64(ch::recv_i64(c, 0), 77);
    ch::close_chan(c);

    t::assert_near_f64(3.14159, 3.1416, 0.001);
    print("STD_PHASE5_OK");
}
"#;
    assert_eq!(run_both(src), "STD_PHASE5_OK\n");
}
