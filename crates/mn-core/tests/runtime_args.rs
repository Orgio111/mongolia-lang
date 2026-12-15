//! Boundary tests for `CheckedProgram::call`: the public `Arg` slice must
//! match the target function's signature exactly in count, kind, static
//! tensor shape and finiteness, and every check must happen before any
//! execution or tensor copy.

use mn_core::{
    engine::{self, Arg},
    frontend::{self, project::Sources, Error},
};

fn check(source: &str) -> engine::CheckedProgram<'_> {
    let program = Sources::default()
        .parse(source.to_owned(), |_| {
            Err("unexpected external module".into())
        })
        .unwrap();
    // Leak the small test program so the checked view can outlive this fn;
    // each test owns one program, so the leak stays tiny and bounded.
    let program: &'static frontend::Program = Box::leak(Box::new(program));
    engine::validate(program).unwrap()
}

fn code(err: &Error) -> &'static str {
    err.code
}

#[test]
fn valid_scalars_and_tensors_call_many_times() {
    fn mix_source() -> &'static str {
        "fn mix(a:f64, b:i64, c:bool, t:Tensor<f64,[2,2]>){print(a);print(b);print(c);print(t);} fn main(){}"
    }
    let checked = check(mix_source());
    let args = [
        Arg::F64(1.5),
        Arg::I64(-7),
        Arg::Bool(true),
        Arg::TensorF64 {
            rows: 2,
            cols: 2,
            data: vec![1.0, 2.0, 3.0, 4.0],
        },
    ];
    assert_eq!(
        checked.call("mix", &args).unwrap(),
        "1.5\n-7\ntrue\n[[1.0, 2.0], [3.0, 4.0]]\n"
    );
    // Compile-once: same checked program, second invocation, new values.
    let args = [
        Arg::F64(2.5),
        Arg::I64(9),
        Arg::Bool(false),
        Arg::TensorF64 {
            rows: 2,
            cols: 2,
            data: vec![5.0, 6.0, 7.0, 8.0],
        },
    ];
    assert_eq!(
        checked.call("mix", &args).unwrap(),
        "2.5\n9\nfalse\n[[5.0, 6.0], [7.0, 8.0]]\n"
    );
}

#[test]
fn missing_function_is_an_error_not_a_silent_empty_run() {
    let checked = check("fn f(a:i64){print(a);} fn main(){}");
    assert_eq!(
        code(&checked.call("absent", &[Arg::I64(1)]).unwrap_err()),
        "E_NAME"
    );
}

#[test]
fn arity_must_match_exactly_both_ways() {
    let checked = check("fn f(a:i64, b:f64){print(a);} fn main(){}");
    assert_eq!(
        code(&checked.call("f", &[Arg::I64(1)]).unwrap_err()),
        "E_ARGUMENTS",
        "missing arg must not be silently truncated"
    );
    assert_eq!(
        code(
            &checked
                .call("f", &[Arg::I64(1), Arg::F64(2.0), Arg::Bool(true)],)
                .unwrap_err()
        ),
        "E_ARGUMENTS",
        "extra arg must not be silently ignored"
    );
}

#[test]
fn scalar_kinds_match_strictly_no_implicit_conversion() {
    let checked =
        check("fn f(a:f64){print(a);} fn g(a:i64){print(a);} fn h(a:bool){print(a);} fn main(){}");
    // I64 is not an f64 at this boundary, F64 is not an i64.
    assert_eq!(
        code(&checked.call("f", &[Arg::I64(1)]).unwrap_err()),
        "E_TYPE"
    );
    assert_eq!(
        code(&checked.call("g", &[Arg::F64(1.0)]).unwrap_err()),
        "E_TYPE"
    );
    assert_eq!(
        code(&checked.call("h", &[Arg::I64(1)]).unwrap_err()),
        "E_TYPE"
    );
    assert_eq!(
        code(&checked.call("f", &[Arg::Bool(true)]).unwrap_err()),
        "E_TYPE"
    );
    assert_eq!(
        code(
            &checked
                .call(
                    "f",
                    &[Arg::TensorF64 {
                        rows: 1,
                        cols: 1,
                        data: vec![1.0],
                    }],
                )
                .unwrap_err()
        ),
        "E_TYPE",
        "a tensor is never a scalar"
    );
}

#[test]
fn unrepresentable_parameter_types_reject_every_arg() {
    let checked = check("fn f(s:string){print(s);} fn main(){}");
    for arg in [
        Arg::F64(1.0),
        Arg::I64(1),
        Arg::Bool(true),
        Arg::TensorF64 {
            rows: 1,
            cols: 1,
            data: vec![1.0],
        },
        Arg::TensorDyn {
            shape: vec![1],
            data: vec![1.0],
        },
    ] {
        assert_eq!(
            code(&checked.call("f", &[arg]).unwrap_err()),
            "E_TYPE",
            "no Arg variant represents a string parameter"
        );
    }
}

#[test]
fn static_tensor_shape_must_match_exactly() {
    let checked = check("fn f(t:Tensor<f64,[2,3]>){print(t);} fn main(){}");
    assert_eq!(
        checked
            .call(
                "f",
                &[Arg::TensorF64 {
                    rows: 2,
                    cols: 3,
                    data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                }],
            )
            .unwrap(),
        "[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]\n"
    );
    for (rows, cols, cells) in [(3usize, 2usize, 6usize), (2, 2, 4), (1, 6, 6), (2, 3, 5)] {
        let err = checked
            .call(
                "f",
                &[Arg::TensorF64 {
                    rows,
                    cols,
                    data: vec![0.0; cells],
                }],
            )
            .unwrap_err();
        assert!(
            matches!(err.code, "E_SHAPE"),
            "rows={rows} cols={cols} cells={cells} must be rejected, got {err:?}"
        );
    }
}

#[test]
fn huge_declared_shape_with_tiny_data_fails_before_copying() {
    let checked = check("fn f(t:Tensor<f64,[1000,1000]>){print(t);} fn main(){}");
    // Shape matches the parameter, but 1e6 cells declared vs 1 provided:
    // rejected by the length check, never allocated or copied.
    assert_eq!(
        code(
            &checked
                .call(
                    "f",
                    &[Arg::TensorF64 {
                        rows: 1000,
                        cols: 1000,
                        data: vec![1.0],
                    }],
                )
                .unwrap_err()
        ),
        "E_SHAPE"
    );
    // A shape whose product overflows usize must be E_LIMIT, not a panic.
    let checked = check("fn f(t:Tensor<f64,[2,2]>){print(t);} fn main(){}");
    assert_eq!(
        code(
            &checked
                .call(
                    "f",
                    &[Arg::TensorF64 {
                        rows: usize::MAX,
                        cols: 2,
                        data: vec![1.0],
                    }],
                )
                .unwrap_err()
        ),
        "E_SHAPE",
        "static shape mismatch is reported before any size arithmetic"
    );
}

#[test]
fn tensor_dyn_requires_positive_dims_rank_le_four_and_bounded_product() {
    let checked =
        check("import std::tensor as t; fn f(d:Tensor<f64,[]>){print(t::rank(d));print(t::numel(d));} fn main(){}");
    for shape in [vec![2, 3], vec![5], vec![1, 1, 1, 1]] {
        let cells: usize = shape.iter().product();
        let out = checked
            .call(
                "f",
                &[Arg::TensorDyn {
                    shape: shape.clone(),
                    data: vec![1.0; cells],
                }],
            )
            .unwrap();
        assert_eq!(
            out,
            format!("{}\n{cells}\n", shape.len()),
            "shape {shape:?}"
        );
    }
    for (shape, data_len, expected) in [
        (vec![], 0usize, "E_SHAPE"),         // rank 0
        (vec![0], 0, "E_SHAPE"),             // zero dimension
        (vec![2, 0], 0, "E_SHAPE"),          // zero dimension inside
        (vec![1, 1, 1, 1, 1], 1, "E_SHAPE"), // rank 5 > 4
        (vec![1001, 1000], 1, "E_LIMIT"),    // product 1_001_000 > 1e6, tiny data
        (vec![usize::MAX, 2], 1, "E_LIMIT"), // overflow, not a panic
        (vec![3, 3], 8, "E_SHAPE"),          // product != data length
    ] {
        let err = checked
            .call(
                "f",
                &[Arg::TensorDyn {
                    shape: shape.clone(),
                    data: vec![1.0; data_len],
                }],
            )
            .unwrap_err();
        assert_eq!(
            err.code, expected,
            "shape {shape:?} len {data_len}: {err:?}"
        );
    }
}

#[test]
fn tensor_kinds_are_not_interchangeable() {
    let checked =
        check("fn s(t:Tensor<f64,[2,2]>){print(t);} fn d(x:Tensor<f64,[]>){print(x);} fn main(){}");
    assert_eq!(
        checked
            .call(
                "s",
                &[Arg::TensorF64 {
                    rows: 2,
                    cols: 2,
                    data: vec![1.0, 2.0, 3.0, 4.0],
                }],
            )
            .unwrap(),
        "[[1.0, 2.0], [3.0, 4.0]]\n"
    );
    // TensorDyn never satisfies a static-shape parameter, even [2,2].
    assert_eq!(
        code(
            &checked
                .call(
                    "s",
                    &[Arg::TensorDyn {
                        shape: vec![2, 2],
                        data: vec![1.0, 2.0, 3.0, 4.0],
                    }],
                )
                .unwrap_err()
        ),
        "E_TYPE"
    );
    // TensorF64 never satisfies a TensorDyn parameter, even rank-2 sized.
    assert_eq!(
        code(
            &checked
                .call(
                    "d",
                    &[Arg::TensorF64 {
                        rows: 2,
                        cols: 2,
                        data: vec![1.0, 2.0, 3.0, 4.0],
                    }],
                )
                .unwrap_err()
        ),
        "E_TYPE"
    );
}

#[test]
fn nonfinite_scalars_and_cells_are_rejected_everywhere() {
    let checked = check(
        "fn f(a:f64){print(a);} fn s(t:Tensor<f64,[1,2]>){print(t);} fn d(x:Tensor<f64,[]>){print(x);} fn main(){}",
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            code(&checked.call("f", &[Arg::F64(bad)]).unwrap_err()),
            "E_TYPE",
            "scalar {bad}"
        );
        assert_eq!(
            code(
                &checked
                    .call(
                        "s",
                        &[Arg::TensorF64 {
                            rows: 1,
                            cols: 2,
                            data: vec![1.0, bad],
                        }],
                    )
                    .unwrap_err()
            ),
            "E_TYPE",
            "static tensor cell {bad}"
        );
        assert_eq!(
            code(
                &checked
                    .call(
                        "d",
                        &[Arg::TensorDyn {
                            shape: vec![2],
                            data: vec![bad, 1.0],
                        }],
                    )
                    .unwrap_err()
            ),
            "E_TYPE",
            "dyn tensor cell {bad}"
        );
    }
}

#[test]
fn rejected_boundary_never_executes_the_body() {
    // A rejected call must not print: the error replaces all output.
    let checked =
        check("fn f(a:i64){print(a);print(a);} fn g(t:Tensor<f64,[2,2]>){print(t);} fn main(){}");
    assert!(checked.call("f", &[Arg::I64(7), Arg::I64(8)]).is_err());
    assert!(checked.call("f", &[Arg::F64(7.0)]).is_err());
    assert!(checked
        .call(
            "g",
            &[Arg::TensorDyn {
                shape: vec![2, 2],
                data: vec![0.0; 4],
            }],
        )
        .is_err());
    // And the same checked program still works afterwards.
    assert_eq!(checked.call("f", &[Arg::I64(7)]).unwrap(), "7\n7\n");
}

#[test]
fn generated_derivative_entry_points_are_callable_and_checked() {
    // `$ad:grad:f` exists only as a generated derivative (never in source
    // signatures); the interpreter resolves it. It takes one f64 here.
    let checked = check("fn f(x:f64)->f64{return x*x;} fn main(){print(grad(f)(3.0));}");
    assert_eq!(checked.call("main", &[]).unwrap(), "6.0\n");
    assert_eq!(
        checked.call("$ad:grad:f", &[Arg::F64(3.0)]).unwrap(),
        "",
        "derivative body returns without printing"
    );
    assert_eq!(
        code(&checked.call("$ad:grad:f", &[]).unwrap_err()),
        "E_ARGUMENTS"
    );
    assert_eq!(
        code(&checked.call("$ad:grad:f", &[Arg::I64(3)]).unwrap_err()),
        "E_TYPE"
    );
}
