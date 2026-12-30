use mn_core::{engine, frontend};

fn run_both(src: &str) -> String {
    let mut sources = frontend::project::Sources::default();
    let prog = sources
        .parse(src.into(), |m| Err(format!("missing module {m}")))
        .expect("parse");
    let checked = engine::validate(&prog).expect("validate");
    let interp_out = checked.run().expect("interpreter run");
    let mir = checked.mir().expect("mir");
    let image = mir.compile(true).expect("compile");
    let bytes = image.encode().expect("encode");
    let decoded = engine::machine::Executable::decode(&bytes).expect("decode MNBC");
    let vm_out = decoded.run().expect("vm run");
    assert_eq!(interp_out, vm_out, "interpreter and VM output mismatch");
    interp_out
}

#[test]
fn quantized_types_and_simd_both_backends_en_and_mn() {
    let en = r#"
import std::simd;
fn main() {
    let q: f8_e4m3 = f8_e4m3(3.5);
    let n: i4 = 5;
    let t: trit = -1;
    let a: SIMD<f64, 4> = simd::vec4(1.0, 2.0, 3.0, 4.0);
    let b: SIMD<f64, 4> = simd::splat4(2.0);
    let c = simd::fma(a, b, a);
    let d = a + b;
    print(q);
    print(n);
    print(t);
    print(simd::dot(a, b));
    print(simd::sum(c));
    print(d);
}
"#;
    let mn = r#"
импорт std::simd;
функц main() {
    хувьсагч q: бодит8 = f8_e4m3(3.5);
    хувьсагч n: бүхэл4 = 5;
    хувьсагч t: трит = -1;
    хувьсагч a: СИМД[бодит64, 4] = simd::vec4(1.0, 2.0, 3.0, 4.0);
    хувьсагч b: СИМД[бодит64, 4] = simd::splat4(2.0);
    хувьсагч c = simd::fma(a, b, a);
    хувьсагч d = a + b;
    хэвлэх(q);
    хэвлэх(n);
    хэвлэх(t);
    хэвлэх(simd::dot(a, b));
    хэвлэх(simd::sum(c));
    хэвлэх(d);
}
"#;
    let out_en = run_both(en);
    let out_mn = run_both(mn);
    assert_eq!(out_en, out_mn);
    assert_eq!(out_en, "3.5\n5\n-1\n20.0\n30.0\nSIMD[3.0, 4.0, 5.0, 6.0]\n");
}

#[test]
fn tile_kernel_lowering_en_and_mn() {
    let en = r#"
@tile(16, 16)
kernel mat_scale(x: f32) -> f32 {
    return x;
}
fn main() {
    print(mat_scale(1.0));
}
"#;
    let mn = r#"
@хавтан(8, 8)
цөм mat_scale(x: бодит32) -> бодит32 {
    буцаах x;
}
функц main() {
    хэвлэх(mat_scale(1.0));
}
"#;
    let ir_en = engine::kernel::lower_kernels(&frontend::parse(en).unwrap());
    assert_eq!(ir_en.len(), 1);
    assert_eq!(ir_en[0].tile, (16, 16));
    assert_eq!(ir_en[0].shared_mem_bytes, 16 * 16 * 4);
    assert!(ir_en[0].gpu_wgsl_ir.contains("@workgroup_size(16, 16, 1)"));

    let ir_mn = engine::kernel::lower_kernels(&frontend::parse(mn).unwrap());
    assert_eq!(ir_mn.len(), 1);
    assert_eq!(ir_mn[0].tile, (8, 8));
    assert!(ir_mn[0].cpu_simd_ir.contains("tile=(8, 8)"));
}

#[test]
fn ad_decorators_and_freeze_stop_grad() {
    let ok = r#"
@grad
fn sq(x: f64) -> f64 {
    return x * x;
}
@checkpoint
fn frozen_mul(x: f64) -> f64 {
    return x * @freeze(x);
}
fn main() {
    print(grad(sq)(3.0));
    print(grad(frozen_mul)(3.0));
}
"#;
    assert_eq!(run_both(ok), "6.0\n3.0\n");

    let bad_target = r#"
@no_grad
fn blocked(x: f64) -> f64 {
    return x * x;
}
fn main() {
    print(grad(blocked)(2.0));
}
"#;
    assert_eq!(
        engine::validate(&frontend::parse(bad_target).unwrap())
            .err()
            .unwrap()
            .code,
        "E_AD"
    );

    let bad_inside = r#"
fn sq(x: f64) -> f64 { return x * x; }
@no_grad
fn caller(x: f64) -> f64 {
    return grad(sq)(x);
}
fn main() { print(caller(2.0)); }
"#;
    assert_eq!(
        engine::validate(&frontend::parse(bad_inside).unwrap())
            .err()
            .unwrap()
            .code,
        "E_AD"
    );
}

#[test]
fn structured_concurrency_channel_and_spawn_both_backends() {
    let en = r#"
import std::sync;
fn main() {
    let ch: Channel[i64] = sync::channel();
    spawn {
        let _ok1 = sync::send(ch, 17);
        let _ok2 = sync::send(ch, 25);
        sync::close(ch);
    }
    let a = match sync::recv(ch) {
        Some(v) => v,
        None => 0
    };
    let b = match sync::recv(ch) {
        Some(v) => v,
        None => 0
    };
    let _eof = match sync::recv(ch) {
        Some(v) => v,
        None => 0
    };
    let sent_after_close = sync::send(ch, 99);
    print(a + b);
    print(sent_after_close);
}
"#;
    let mn = r#"
импорт std::sync;
функц main() {
    хувьсагч ch: Суваг[бүхэл64] = sync::channel();
    ажил {
        хувьсагч _ok1 = sync::send(ch, 17);
        хувьсагч _ok2 = sync::send(ch, 25);
        sync::close(ch);
    }
    хувьсагч a = тохируулах sync::recv(ch) {
        Байгаа(v) => v,
        Хоосон => 0
    };
    хувьсагч b = тохируулах sync::recv(ch) {
        Байгаа(v) => v,
        Хоосон => 0
    };
    хувьсагч _eof = тохируулах sync::recv(ch) {
        Байгаа(v) => v,
        Хоосон => 0
    };
    хувьсагч sent_after_close = sync::send(ch, 99);
    хэвлэх(a + b);
    хэвлэх(sent_after_close);
}
"#;
    let out_en = run_both(en);
    let out_mn = run_both(mn);
    assert_eq!(out_en, out_mn);
    assert_eq!(out_en, "42\nfalse\n");

    let bad_ret = "fn main() { spawn { return; } }";
    assert_eq!(
        engine::validate(&frontend::parse(bad_ret).unwrap())
            .err()
            .unwrap()
            .code,
        "E_CONTROL"
    );
}

#[test]
fn concurrent_ping_pong_rendezvous_mnbc19_and_fan_in() {
    let ping_en = r#"
import std::sync;
fn main() {
    let req: Channel[i64] = sync::channel();
    let resp: Channel[i64] = sync::channel();
    spawn {
        let v = match sync::recv(req) {
            Some(x) => x,
            None => 0
        };
        let _ok = sync::send(resp, v * 3);
        sync::close(resp);
    }
    let _sent = sync::send(req, 14);
    sync::close(req);
    let out = match sync::recv(resp) {
        Some(x) => x,
        None => -1
    };
    print(out);
}
"#;
    let ping_mn = r#"
импорт std::sync;
функц main() {
    хувьсагч req: Суваг[бүхэл64] = sync::channel();
    хувьсагч resp: Суваг[бүхэл64] = sync::channel();
    ажил {
        хувьсагч v = тохируулах sync::recv(req) {
            Байгаа(x) => x,
            Хоосон => 0
        };
        хувьсагч _ok = sync::send(resp, v * 3);
        sync::close(resp);
    }
    хувьсагч _sent = sync::send(req, 14);
    sync::close(req);
    хувьсагч out = тохируулах sync::recv(resp) {
        Байгаа(x) => x,
        Хоосон => -1
    };
    хэвлэх(out);
}
"#;
    let out_en = run_both(ping_en);
    let out_mn = run_both(ping_mn);
    assert_eq!(out_en, "42\n");
    assert_eq!(out_mn, "42\n");

    let mut sources = frontend::project::Sources::default();
    let program = sources
        .parse(ping_en.into(), |m| Err(format!("missing module {m}")))
        .unwrap();
    let checked = engine::validate(&program).unwrap();
    let mir = checked.mir().unwrap();
    let exec = mir.compile(true).unwrap();
    let wire = exec.encode().unwrap();
    assert_eq!(&wire[..6], b"MNBC\x13\x00", "Op::Spawn must emit MNBC 19");
    let decoded = engine::machine::Executable::decode(&wire).unwrap();
    let (vm_out, _) = decoded.execute(engine::machine::Limits::default()).unwrap();
    assert_eq!(vm_out, "42\n");

    let fan_in = r#"
import std::sync;
fn main() {
    let ch: Channel[i64] = sync::channel();
    spawn {
        let _a = sync::send(ch, 19);
    }
    spawn {
        let _b = sync::send(ch, 23);
    }
    let x = match sync::recv(ch) {
        Some(v) => v,
        None => 0
    };
    let y = match sync::recv(ch) {
        Some(v) => v,
        None => 0
    };
    sync::close(ch);
    print(x + y);
}
"#;
    assert_eq!(run_both(fan_in), "42\n");
}

#[test]
fn structured_ai_stdlib_both_backends() {
    let src = r#"
import std::ai::structured as ai_s;
fn main() {
    let p = ai_s::render_prompt("assistant", "extract", "user=42");
    let ok_json = "{\"tool\":\"search\",\"count\":7}";
    let bad_json = "{\"tool\":";
    print(ai_s::validate_json(ok_json));
    print(ai_s::validate_json(bad_json));
    print(ai_s::verify_tool_call(ok_json));
    print(ai_s::extract_text(ok_json, "tool"));
    let n = match ai_s::extract_int(ok_json, "count") {
        Some(v) => v,
        None => -1
    };
    print(n);
    print(p);
}
"#;
    let out = run_both(src);
    assert_eq!(
        out,
        "true\nfalse\ntrue\nsearch\n7\n[ROLE: assistant]\n[TASK: extract]\n[INPUT: user=42]\n"
    );
}
