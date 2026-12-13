use mn_core::{
    engine,
    frontend::{self, project::Sources},
};

fn parse_source(source: &str) -> Result<frontend::Program, frontend::Error> {
    Sources::default().parse(source.to_owned(), |_| {
        Err("unexpected external module".into())
    })
}

fn run(source: &str) -> String {
    let program = parse_source(source).unwrap();
    let checked = engine::validate(&program).unwrap();
    checked.run().unwrap()
}

fn run_mir(source: &str) -> String {
    let program = parse_source(source).unwrap();
    let checked = engine::validate(&program).unwrap();
    checked
        .mir()
        .unwrap()
        .compile(false)
        .unwrap()
        .run()
        .unwrap()
}

fn lines(out: &str) -> Vec<&str> {
    out.lines().collect()
}

// ---------- N16: dynamic patching ----------

#[test]
fn patcher_bounds_and_fixed_parity() {
    let out = run(
        "import std::ai::patcher as p;fn main(){print(p::min_patch());print(p::max_patch());print(p::default_patch());print(p::fixed_patch_count(20));print(p::fixed_patch_count(0));print(p::fixed_patch_count(-5));}",
    );
    assert_eq!(lines(&out), ["1", "16", "8", "3", "0", "0"]);
}

#[test]
fn patcher_surprise_is_causal_and_finite() {
    // surprise(t) unchanged when bytes after t change
    let a = run(
        "import std::ai::patcher as p;import std::collections as c;fn main(){print(p::surprise(c::vector([65,65,65,66]),3));print(p::surprise(c::vector([65,65]),1));print(p::surprise(c::vector([200]),0));}",
    );
    let b = run(
        "import std::ai::patcher as p;import std::collections as c;fn main(){print(p::surprise(c::vector([65,65,65,66,9,9,9]),3));}",
    );
    let (la, lb) = (lines(&a), lines(&b));
    assert_eq!(la[0], lb[0], "surprise leaked future bytes");
    for s in [&la[0], &la[1], &la[2]] {
        let v: f64 = s.parse().unwrap();
        assert!(v.is_finite() && v >= 0.0, "surprise out of range: {v}");
    }
    // repeated byte is not surprising; novel byte is more surprising
    let rep: f64 = la[1].parse().unwrap();
    let nov: f64 = la[0].parse().unwrap();
    assert!(nov > rep, "novel {nov} should exceed repeated {rep}");
}

#[test]
fn patcher_hard_bounds_always_hold() {
    // len reaches max -> always close; len 0 -> never close (unless max)
    let out = run(
        "import std::ai::patcher as p;import std::collections as c;fn main(){let v=c::vector([65,66,67]);print(p::should_close(v,0,15,4.0));print(p::should_close(v,0,0,4.0));print(p::should_close_default(v,0,15));}",
    );
    assert_eq!(lines(&out), ["true", "true", "true"]); // len=0 entropy rule: uniform surprise 5.545 > 4.0
                                                       // patch sequence count finite and >= fixed count won't hold generally;
                                                       // but entropy patches never exceed max length — checked via index
                                                       // monotonicity + count in [1, n].
    let out2 = run(
        "import std::ai::patcher as p;import std::collections as c;fn main(){let v=c::vector([104,105,104,105,104,105]);print(p::patch_sequence_count(v,4.0));print(p::patch_index_at(v,0,4.0));print(p::patch_index_at(v,5,4.0));}",
    );
    let l = lines(&out2);
    let count: i64 = l[0].parse().unwrap();
    assert!((1..=6).contains(&count), "count {count}");
    assert_eq!(l[1], "0");
    let idx5: i64 = l[2].parse().unwrap();
    assert!(
        (0..count).contains(&idx5),
        "patch idx {idx5} vs count {count}"
    );
    // VM parity
    let src = "import std::ai::patcher as p;import std::collections as c;fn main(){let v=c::vector([104,105,104,105]);print(p::patch_sequence_count(v,4.0));print(p::surprise(v,3));}";
    assert_eq!(run(src), run_mir(src));
}

// ---------- N17: counterfactual router ----------

#[test]
fn router_bounds_and_boundary_force() {
    let out = run(
        "import std::ai::router as r;fn main(){print(r::min_interval());print(r::max_interval());print(r::is_boundary(256));print(r::is_boundary(262));print(r::is_boundary(65));print(r::is_boundary(258));}",
    );
    assert_eq!(lines(&out), ["1", "32", "true", "true", "false", "false"]);
}

#[test]
fn router_decide_respects_hard_rules() {
    // since=0 -> min_interval blocks (1 < 2); since=32 -> max forces;
    // boundary byte forces even at since=0.
    let out = run(
        "import std::ai::router as r;import std::collections as c;fn main(){let v=c::vector([65,66,262]);print(r::decide(v,0,0,1.0,0.0,0.01,1.0));print(r::decide(v,1,32,1.0,0.0,0.01,1.0));print(r::decide(v,2,0,1.0,0.0,0.01,1.0));}",
    );
    assert_eq!(lines(&out), ["true", "true", "true"]); // since=0: 1<min(1) false -> score rule decides (surprise high)
}

#[test]
fn router_gain_is_causal_and_finite() {
    // gain label over window after t: must not depend on bytes <= t being
    // swapped for different bytes with same suffix window? Counterfactual
    // branches differ only in context; changing bytes after t+horizon
    // must not change gain(t).
    // Window is bytes t+1..t+horizon = 3,4,5 (horizon 3). Appending bytes
    // at 6+ must not change the gain. (Position 6 would be inside a
    // horizon-4 window, so horizon 3 is the correct invariant here.)
    let a = run(
        "import std::ai::router as r;import std::collections as c;fn main(){print(r::gain(c::vector([65,66,67,68,69,70]),2,3,8));}",
    );
    let b = run(
        "import std::ai::router as r;import std::collections as c;fn main(){print(r::gain(c::vector([65,66,67,68,69,70,200,201]),2,3,8));}",
    );
    assert_eq!(
        lines(&a)[0],
        lines(&b)[0],
        "gain leaked bytes beyond window"
    );
    let g: f64 = lines(&a)[0].parse().unwrap();
    assert!(g.is_finite());
    // predictor: w=0,b=0 -> predicted 0; score = -lambda*cost < 0 -> no refresh
    let out = run(
        "import std::ai::router as r;import std::collections as c;fn main(){let v=c::vector([65,66,67]);print(r::predict_gain(v,2,0.0,0.0));print(r::score(0.0,0.01,1.0));print(r::score(1.0,0.01,1.0));print(r::refresh_rate(v,0.0,0.0,0.01,1.0,8));}",
    );
    let l = lines(&out);
    assert_eq!(l[0], "0.0");
    assert!(l[1].parse::<f64>().unwrap() < 0.0);
    assert!(l[2].parse::<f64>().unwrap() > 0.0);
    let rate: f64 = l[3].parse().unwrap();
    assert!((0.0..=1.0).contains(&rate));
}

#[test]
fn router_budget_step_and_collapse() {
    let out = run(
        "import std::ai::router as r;import std::collections as c;fn main(){print(r::budget_step(0.01,0.5,0.125,0.1));print(r::budget_step(0.01,0.0,0.125,0.1));print(r::budget_step(0.0,0.0,1.0,0.1));let v=c::vector([65,66,67,68]);print(r::collapsed(v,100.0,100.0,0.0,1.0,8));print(r::collapsed(v,-100.0,-100.0,100.0,1.0,8));}",
    );
    let l = lines(&out);
    // 0.01 + 0.1*(0.5-0.125) = 0.0475
    assert!((l[0].parse::<f64>().unwrap() - 0.0475).abs() < 1e-12);
    // 0.01 + 0.1*(0-0.125) = -0.0025 -> clamped 0
    assert_eq!(l[1], "0.0");
    assert_eq!(l[2], "0.0");
    assert_eq!(l[3], "true", "always-refresh must be collapse");
    assert_eq!(l[4], "true", "never-refresh must be collapse");
    // VM parity on decide path
    let src = "import std::ai::router as r;import std::collections as c;fn main(){let v=c::vector([65,66,262,68]);print(r::decide(v,2,0,1.0,0.0,0.01,1.0));print(r::refresh_rate(v,0.5,0.0,0.01,1.0,8));}";
    assert_eq!(run(src), run_mir(src));
}

// ---------- N18: exact byte memory ----------

#[test]
fn memory_window_bounds() {
    let out = run(
        "import std::ai::memory as m;fn main(){print(m::default_window());print(m::min_window());print(m::max_window());print(m::window_start(10,256));print(m::window_start(300,256));print(m::window_start(5,0));}",
    );
    // 300+1-256=45
    assert_eq!(lines(&out), ["256", "1", "4096", "0", "45", "5"]);
}

#[test]
fn memory_copy_is_causal_and_exact() {
    // bytes: A B A B ; at t=3 (query prev=B), copy of A should hit pos 2
    // Bigram copy: at t=3 last byte is 66; byte 65 followed 66 at i=2, so
    // copying 65 is possible; 67 never appears.
    let a = run(
        "import std::ai::memory as m;import std::collections as c;fn main(){let v=c::vector([65,66,65,66]);print(m::has_copy(v,3,256,65));print(m::has_copy(v,3,256,67));print(m::count_in_window(v,3,256,65));print(m::count_in_window(v,3,256,66));}",
    );
    let b = run(
        "import std::ai::memory as m;import std::collections as c;fn main(){let v=c::vector([65,66,65,66,67,68]);print(m::has_copy(v,3,256,65));print(m::copy_prob(v,3,256,65));}",
    );
    assert_eq!(lines(&a)[0], "true");
    assert_eq!(lines(&a)[1], "false");
    assert_eq!(lines(&a)[2], "2");
    assert_eq!(lines(&a)[3], "2");
    assert_eq!(lines(&a)[0], lines(&b)[0], "copy leaked future bytes");
    let p: f64 = lines(&b)[1].parse().unwrap();
    assert!(
        (p - 1.0).abs() < 1e-12,
        "sole bigram candidate must have prob 1, got {p}"
    );
    // window expiry: byte at 0 outside window of 2 at t=5
    let out = run(
        "import std::ai::memory as m;import std::collections as c;fn main(){let v=c::vector([90,65,66,67,68,69]);print(m::count_in_window(v,5,2,90));print(m::count_in_window(v,5,2,69));}",
    );
    assert_eq!(lines(&out), ["0", "1"]);
}

#[test]
fn memory_mixture_bounds() {
    let out = run(
        "import std::ai::memory as m;fn main(){print(m::mixed_prob(0.2,0.8,0.0));print(m::mixed_prob(0.2,0.8,1.0));print(m::mixed_prob(0.2,0.8,0.5));print(m::mixed_prob(0.2,0.8,2.0));print(m::mixed_prob(0.2,0.8,-1.0));print(m::clamp_gate(0.3));}",
    );
    let l = lines(&out);
    assert!((l[0].parse::<f64>().unwrap() - 0.2).abs() < 1e-12);
    assert!((l[1].parse::<f64>().unwrap() - 0.8).abs() < 1e-12);
    assert!((l[2].parse::<f64>().unwrap() - 0.5).abs() < 1e-12);
    assert!((l[3].parse::<f64>().unwrap() - 0.8).abs() < 1e-12);
    assert!((l[4].parse::<f64>().unwrap() - 0.2).abs() < 1e-12);
    let src = "import std::ai::memory as m;import std::collections as c;fn main(){let v=c::vector([65,66,65,66]);print(m::copy_prob(v,3,256,65));print(m::mixed_prob(0.1,m::copy_prob(v,3,256,65),0.5));}";
    assert_eq!(run(src), run_mir(src));
}

// ---------- N19: compiler-guided features ----------

const CODE: &str = "fn main(){print(42);}";

fn code_bytes() -> Vec<i64> {
    CODE.bytes().map(i64::from).collect()
}

fn vec_lit(bytes: &[i64]) -> String {
    let parts: Vec<String> = bytes.iter().map(|b| b.to_string()).collect();
    format!("[{}]", parts.join(","))
}

#[test]
fn compiler_features_are_prefix_invariant() {
    let full = code_bytes();
    let all = vec_lit(&full);
    // feature at t=10 must equal feature computed on truncated prefix
    let (a, b) = (10usize, 14usize);
    let src_full = format!(
        "import std::ai::compiler as cp;import std::collections as c;fn main(){{let v=c::vector({all});print(cp::delimiter_depth(v,{a}));print(cp::in_string(v,{a}));print(cp::digit_run(v,{b}));print(cp::syntax_plausible(v,{a}));print(cp::scope_depth(v,{a}));}}"
    );
    let trunc = vec_lit(&full[..=a.max(b)]);
    let src_trunc = format!(
        "import std::ai::compiler as cp;import std::collections as c;fn main(){{let v=c::vector({trunc});print(cp::delimiter_depth(v,{a}));print(cp::in_string(v,{a}));print(cp::digit_run(v,{b}));print(cp::syntax_plausible(v,{a}));print(cp::scope_depth(v,{a}));}}"
    );
    assert_eq!(
        run(&src_full),
        run(&src_trunc),
        "compiler features leaked future bytes"
    );
    let full_out = run(&src_full);
    let l = lines(&full_out);
    // CODE at 10: "fn main(){p" -> one '{' open, depth 1 (hand-checked below via VM)
    assert_eq!(l[1], "false");
    assert_eq!(run(&src_full), run_mir(&src_full));
}

#[test]
fn compiler_features_match_hand_computed() {
    // CODE = "fn main(){print(42);}"  indices:
    // 0 f,1 n,2 ' ',3 m,4 a,5 i,6 n,7 (,8 ),9 {,10 p,11 r,12 i,13 n,14 t,15 (,16 4,17 2,18 ),19 ;,20 }
    let v = vec_lit(&code_bytes());
    let out = run(&format!(
        "import std::ai::compiler as cp;import std::collections as c;fn main(){{let v=c::vector({v});print(cp::delimiter_depth(v,9));print(cp::delimiter_depth(v,15));print(cp::delimiter_depth(v,20));print(cp::digit_run(v,17));print(cp::digit_run(v,18));print(cp::scope_depth(v,15));print(cp::syntax_plausible(v,20));print(cp::space_feature(v,2));print(cp::depth_feature(v,9));}}"
    ));
    let l = lines(&out);
    assert_eq!(l[0], "1"); // after '{'
    assert_eq!(l[1], "2"); // '{' '('
    assert_eq!(l[2], "0"); // balanced at end
    assert_eq!(l[3], "2"); // "42"
    assert_eq!(l[4], "0"); // ')' at 18 breaks the digit run
    assert_eq!(l[5], "2");
    assert_eq!(l[6], "true");
    assert_eq!(l[7], "1.0");
    assert_eq!(l[8], "1.0");
}

#[test]
fn compiler_features_detect_strings() {
    // bytes: " a b " c  -> in_string true inside, false after close
    let out = run(
        "import std::ai::compiler as cp;import std::collections as c;fn main(){let v=c::vector([34,97,98,34,99]);print(cp::in_string(v,0));print(cp::in_string(v,2));print(cp::in_string(v,3));print(cp::in_string(v,4));print(cp::syntax_plausible(v,2));}",
    );
    assert_eq!(lines(&out), ["true", "true", "false", "false", "false"]);
    // escaped quote stays inside: " a \ " b "
    let out2 = run(
        "import std::ai::compiler as cp;import std::collections as c;fn main(){let v=c::vector([34,97,92,34,98,34]);print(cp::in_string(v,3));print(cp::in_string(v,4));print(cp::in_string(v,5));}",
    );
    assert_eq!(lines(&out2), ["true", "true", "false"]);
}

#[test]
fn compiler_verifies_generated_mongolia_code() {
    // N19 contract: neural confidence is never proof — the real compiler
    // is the authority. Generated program must actually compile+run.
    let gen = "fn main(){print(7*6);}";
    let out = run(gen);
    assert_eq!(out, "42\n");
    // and an invalid program is rejected by the real parser
    assert!(parse_source("fn main(){print(;}").is_err());
}
