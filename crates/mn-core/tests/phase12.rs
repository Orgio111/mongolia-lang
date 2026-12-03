use mn_core::{
    engine::{
        machine::{Executable, Limits},
        validate,
    },
    frontend::parse,
};
fn parity(src: &str) {
    let ast = parse(src).unwrap();
    let c = validate(&ast).unwrap();
    let want = c.run();
    let m = c.mir().unwrap();
    assert_eq!(m.dump(), c.mir().unwrap().dump());
    for opt in [false, true] {
        let e = m.compile(opt).unwrap();
        assert_eq!(e.run(), want);
        let bin = e.encode().unwrap();
        let loaded = Executable::decode(&bin).unwrap();
        assert_eq!(loaded.run(), want);
        assert_eq!(loaded.encode().unwrap(), bin);
    }
}
#[test]
fn generated_bilingual_calls_and_matrices() {
    for n in -20..25 {
        for (f, r, p, k) in [
            ("fn", "return", "print", "f64"),
            ("функц", "буцаах", "хэвлэх", "бодит64"),
        ] {
            parity(&format!("{f} f(a:i64,b:i64)->f64{{{r} {k}(a*b)/2.0;}} {f} main(){{let a=[[f({n},3),2.0]];{p}(a@[[1.0],[2.0]]);}}"));
        }
    }
}
#[test]
fn errors_depth_nan_zero_and_outputs() {
    for src in [
        "fn main(){print(1);print(1/0);}",
        "fn main(){print(9223372036854775807+1);}",
        "fn f()->i64{return 2+f();}fn main(){print(f());}",
        "fn main(){main();}",
        "fn main(){print(i64(0.0/0.0));}",
        "fn main(){print(-0.0);print(1.0/0.0);print(0.0/0.0);}",
        "fn f(){} fn main(){print(f());print(true);print(\"Монгол\");return;}",
        "fn main(){let a=[[9.0]];print(a+a);print(a-a);print(a*a);print(a/a);}",
        "fn f(a:i64,b:i64)->i64{return a-b;}fn main(){print(f(1/0,9223372036854775807+1));}",
    ] {
        parity(src);
    }
    let row = format!("[[{}]]", vec!["1.0"; 110].join(","));
    let col = format!("[{}]", vec!["[1.0]"; 110].join(","));
    parity(&format!("fn main(){{let a={col}@{row};print(a@a);}}"));
}
#[test]
fn dispatch_reduction_and_cleanup() {
    let ast =
        parse("fn f()->i64{return 42;}fn main(){let a=[[1.0]];print(a);print(f());}").unwrap();
    let m = validate(&ast).unwrap().mir().unwrap();
    let raw = m.compile(false).unwrap();
    let opt = m.compile(true).unwrap();
    let (a, r) = raw.execute(Limits::default()).unwrap();
    let (b, s) = opt.execute(Limits::default()).unwrap();
    assert_eq!(a, b);
    assert!(s.instructions < r.instructions);
    assert_eq!(s.tensor_bytes, 16);
    assert_eq!(s.peak_frames, 2);
    for lim in [
        Limits {
            instructions: 2,
            ..Limits::default()
        },
        Limits {
            tensor_bytes: 8,
            ..Limits::default()
        },
        Limits {
            live_values: 0,
            ..Limits::default()
        },
    ] {
        assert_eq!(opt.execute(lim).unwrap_err().error.code, "E_LIMIT");
        assert_eq!(opt.run().unwrap(), a);
    }
}
#[test]
fn transaction_output_and_local_copy_limits() {
    let s = "m".repeat(250001);
    parity(&format!("fn main(){{let x=\"{s}\";x;x;x;x;}}"));
    parity(&format!(
        "fn main(){{print(\"{s}\");print(\"{s}\");print(\"{s}\");print(\"{s}\");}}"
    ));
}
