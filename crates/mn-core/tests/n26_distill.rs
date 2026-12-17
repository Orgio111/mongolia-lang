use mn_core::{engine, frontend::project::Sources};

fn source(src: &str) -> Vec<f64> {
    let program = Sources::default()
        .parse(src.to_owned(), |p| Err(format!("unexpected {p}")))
        .unwrap();
    let checked = engine::validate(&program).unwrap();
    let out = checked.run().unwrap();
    assert_eq!(
        out,
        checked
            .mir()
            .unwrap()
            .compile(false)
            .unwrap()
            .run()
            .unwrap()
    );
    out.lines().map(|x| x.parse().unwrap()).collect()
}

fn run(body: &str) -> Vec<f64> {
    source(&format!("import std::ai::distill as d; import std::collections as c; import std::error as e; fn main(){{{body}}}"))
}

#[test]
fn temperature_kl_ce() {
    let v = run("print(d::token_loss(-1.0,2.0,1,2.0,0.7));
        print(d::token_loss(-1000.0,1000.0,0,2.0,1.0));
        print(d::token_loss(1000.0,1000.0,0,2.0,1.0));
        print(d::token_loss(1000.0,-1000.0,0,2.0,0.0));");
    let p = 1.0 / (1.0 + (-1.0_f64).exp());
    let s = 1.0 / (1.0 + 0.5_f64.exp());
    let kl = p * (p / s).ln() + (1.0 - p) * ((1.0 - p) / (1.0 - s)).ln();
    assert!((v[0] - (2.8 * kl + 0.3 * 1.0_f64.exp().ln_1p())).abs() < 1e-10);
    assert_eq!(v[1..], [2000., 0., 1000.]);
}

#[test]
fn frozen_teacher_and_student_gradient() {
    let v = run(
        "let x=c::vector([0,1,0,1]); let q=c::vector([4,-4,4]); let m=c::vector([1,1,1]);
        print(d::loss(x,q,m,0.5,2.0,0.7,0.0,0.0));
        print(d::train(x,q,m,0.5,2.0,0.7,0,0.0,1.0,1));
        let a=d::train(x,q,m,0.5,2.0,0.7,0,0.0,1.0,6);
        let b=d::train(x,q,m,0.5,2.0,0.7,1,0.0,1.0,6);
        print(d::loss(x,q,m,0.5,2.0,0.7,a,b));
        print(d::loss(x,q,m,0.5,2.0,0.7,0.0,0.0));
        print(e::unwrap_or(c::get(q,1),0));",
    );
    let expected = (1.4 * (1.0 / (1.0 + (-1.0_f64).exp()) - 0.5) + 0.15) * 2.0 / 3.0;
    assert!((v[1] - expected).abs() < 1e-10);
    assert!(v[2] < v[0]);
    assert_eq!(v[0], v[3]);
    assert_eq!(v[4], -4.);
}

#[test]
fn offline_mask_and_prefix() {
    let v = run("let x=c::vector([0,0,1,0,1]); let m=c::vector([0,1,1,1]);
        let a=d::train_sequence(x,m,0,0.0,1.0,6); let b=d::train_sequence(x,m,1,0.0,1.0,6);
        print(d::sequence_loss(x,m,a,b)); print(d::sequence_loss(x,m,0.0,0.0));
        print(d::train_sequence(x,c::vector([0,1,0,0]),0,0.0,1.0,1));
        print(d::train_sequence(c::vector([0,0,1,1,1]),c::vector([0,1,0,0]),0,0.0,1.0,1));");
    assert!(v[0] < v[1]);
    assert_eq!(v[2..], [0.5, 0.5]);
}

#[test]
fn invalid_alignment() {
    let v = run("let x=c::vector([0,1,0]); let m=c::vector([1,1]);
        print(e::unwrap_or(e::code(d::validate(x,x,m,1.0,1.0,0.5)),0));
        print(e::unwrap_or(e::code(d::validate(c::vector([0,1,2]),m,m,1.0,1.0,0.5)),0));
        print(e::unwrap_or(e::code(d::validate(x,m,c::vector([2,1]),1.0,1.0,0.5)),0));
        print(e::unwrap_or(e::code(d::validate(x,m,c::vector([0,0]),1.0,1.0,0.5)),0));
        print(e::unwrap_or(e::code(d::validate(x,m,m,1.0,0.0,0.5)),0));
        print(d::loss(x,m,m,1.0,1.0,1.1,0.0,0.0));
        print(d::train(x,x,m,1.0,1.0,0.5,0,3.0,1.0,2));");
    assert_eq!(v, [1., 2., 3., 4., 5., -1., 3.]);
}

#[test]
fn bilingual_training() {
    let en = run("print(d::train_sequence(c::vector([0,1,0]),c::vector([1,1]),0,0.0,1.0,1));");
    let mn=source("импорт std::ai::distill гэж сан; импорт std::collections гэж ц; функц main(){хэвлэх(сан::train_sequence(ц::vector([0,1,0]),ц::vector([1,1]),0,0.0,1.0,1));}");
    assert_eq!(en, mn);
    assert_eq!(mn, [0.25]);
}

#[test]
fn masked_teacher_rows_have_no_effect() {
    let v = run("let x=c::vector([0,0,1]); let m=c::vector([0,1]);
        let a=c::vector([-1000,2]); let b=c::vector([1000,2]);
        print(d::loss(x,a,m,1.0,2.0,0.6,0.1,0.0));
        print(d::token_loss(0.1,2.0,1,2.0,0.6));
        print(d::train(x,a,m,1.0,2.0,0.6,0,0.1,1.0,2));
        print(d::train(x,b,m,1.0,2.0,0.6,0,0.1,1.0,2));
        print(d::sequence_loss(x,c::vector([1,1,1]),0.0,0.0));");
    assert_eq!(v[0], v[1]);
    assert_eq!(v[2], v[3]);
    assert_eq!(v[4], -1.0);
}
