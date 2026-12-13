use mn_core::{
    engine::{self, machine::Executable},
    frontend::{self, project::Sources},
};

fn parse_source(source: &str) -> Result<frontend::Program, frontend::Error> {
    Sources::default().parse(source.to_owned(), |_| {
        Err("unexpected external module".into())
    })
}

fn parity(source: &str, expected: &str) {
    let program = parse_source(source).unwrap();
    let checked = engine::validate(&program).unwrap();
    assert_eq!(checked.run().unwrap(), expected, "reference: {source}");
    let mir = checked.mir().unwrap();
    for optimize in [false, true] {
        let executable = mir.compile(optimize).unwrap();
        assert_eq!(
            executable.run().unwrap(),
            expected,
            "vm opt={optimize}: {source}"
        );
        let encoded = executable.encode().unwrap();
        assert_eq!(
            Executable::decode(&encoded).unwrap().run().unwrap(),
            expected,
            "mnbc opt={optimize}: {source}"
        );
    }
}

fn num(out: &str, idx: usize) -> f64 {
    out.lines().nth(idx).unwrap().trim().parse().unwrap()
}

fn close(got: f64, want: f64, label: &str) {
    assert!((got - want).abs() < 1e-9, "{label}: got {got}, want {want}");
}

fn run_reference(source: &str) -> String {
    let program = parse_source(source).unwrap();
    engine::validate(&program).unwrap().run().unwrap()
}

#[test]
fn ad_exp_log_sqrt_match_analytic_derivatives() {
    // f(x)=exp(log x)+sqrt(x)=x+sqrt(x); f'(x)=1+1/(2*sqrt(x))
    let out = run_reference(
        "import std::math as m;fn f(x:f64)->f64{return m::exp(m::log(x))+m::sqrt(x);}fn main(){print(grad(f)(2.0));print(grad(f)(4.0));}",
    );
    close(
        num(&out, 0),
        1.0 + 1.0 / (2.0 * 2.0f64.sqrt()),
        "grad composite x=2",
    );
    close(num(&out, 1), 1.25, "grad composite x=4");

    let out = run_reference(
        "import std::math as m;fn g(x:f64)->f64{return m::exp(x);}fn main(){print(grad(g)(1.0));print(jvp(g)(1.0,2.0));print(vjp(g)(1.0,0.5));}",
    );
    close(num(&out, 0), 1.0f64.exp(), "grad exp");
    close(num(&out, 1), 2.0 * 1.0f64.exp(), "jvp exp");
    close(num(&out, 2), 0.5 * 1.0f64.exp(), "vjp exp");

    let out = run_reference(
        "import std::math as m;fn h(x:f64)->f64{return m::log(x);}fn main(){print(grad(h)(2.0));print(jvp(h)(2.0,3.0));print(vjp(h)(2.0,0.5));}",
    );
    close(num(&out, 0), 0.5, "grad log");
    close(num(&out, 1), 1.5, "jvp log");
    close(num(&out, 2), 0.25, "vjp log");

    let out = run_reference(
        "import std::math as m;fn s(x:f64)->f64{return m::sqrt(x);}fn main(){print(grad(s)(4.0));print(jvp(s)(4.0,3.0));print(vjp(s)(4.0,0.5));}",
    );
    close(num(&out, 0), 0.25, "grad sqrt");
    close(num(&out, 1), 0.75, "jvp sqrt");
    close(num(&out, 2), 0.125, "vjp sqrt");
}

#[test]
fn ad_exp_log_sqrt_vm_parity() {
    parity(
        "import std::math as m;fn f(x:f64)->f64{return m::exp(m::log(x))+m::sqrt(x);}fn main(){print(grad(f)(4.0));}",
        "1.25\n",
    );
}

#[test]
fn ordering_comparisons_match_on_all_backends() {
    parity(
        "fn main(){print(1<2);print(2<1);print(1>2);print(2>1);print(1<1);print(2.5>2.0);print(1==1);}",
        "true\nfalse\nfalse\ntrue\nfalse\ntrue\ntrue\n",
    );
    // extended numerics through VM Lt dispatch
    parity(
        "fn main(){let a:u32=3;let b:u32=4;print(a<b);print(b<a);let c=f32(1.5);print(c<f32(2.5));}",
        "true\nfalse\ntrue\n",
    );
    // ordering rejects non-numeric and mixed types
    for src in [
        "fn main(){print(true<false);}",
        "fn main(){let a:i64=1;let b:u32=2;print(a<b);}",
        "fn main(){print(\"a\"<\"b\");}",
    ] {
        let err = parse_source(src)
            .and_then(|p| engine::check(&p))
            .expect_err("must reject");
        assert_eq!(err.code, "E_TYPE", "{src}");
    }
}
