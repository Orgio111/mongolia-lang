use super::*;
fn image(blocks: Vec<Vec<Op>>) -> Module<Inst> {
    Module {
        entry: 0,
        constants: vec![Literal::Int(5), Literal::Int(6), Literal::Bool(true)],
        functions: vec![Function {
            params: vec![],
            result: Type::Unit,
            blocks: blocks
                .into_iter()
                .map(|b| {
                    b.into_iter()
                        .map(|op| Inst {
                            op,
                            span: Span::default(),
                        })
                        .collect()
                })
                .collect(),
        }],
    }
}
#[test]
fn cfg_and_boolean_ops() {
    use Op::*;
    for (cmp, want) in [(Lt, "5\n"), (Eq, "6\n")] {
        let m = image(vec![
            vec![
                Const(0),
                Bind,
                Local(0),
                Const(1),
                cmp,
                Const(2),
                And,
                Not,
                Branch(1, 2),
            ],
            vec![Const(1), Print, Jump(3)],
            vec![Const(0), Print, Jump(3)],
            vec![UnitReturn],
        ]);
        let bytes = Mir::from_ops(m)
            .unwrap()
            .compile(true)
            .unwrap()
            .encode()
            .unwrap();
        let e = Executable::decode(&bytes).unwrap();
        let mut trace = Vec::new();
        let (out, stats) = e
            .execute_traced(Limits::default(), |f, b, i, _| trace.push((f, b, i)))
            .unwrap();
        assert_eq!(out, want);
        assert_eq!(trace.len(), stats.instructions);
        assert_eq!(trace.last(), Some(&(0, 3, 0)));
    }
}
#[test]
fn verifier_requires_valid_types_locals_and_edges() {
    use Op::*;
    let should_fail = [
        vec![vec![]],
        vec![vec![Jump(1)]],
        vec![vec![Const(0), Branch(0, 0)]],
        vec![vec![Print, UnitReturn]],
        vec![vec![Local(0), Drop, UnitReturn]],
        vec![vec![Call(1, 0), Drop, UnitReturn]],
        vec![vec![Const(99), Drop, UnitReturn]],
        vec![vec![Const(0), Return]],
        vec![vec![Const(0), UnitReturn]],
        vec![vec![Tensor(usize::MAX, 2), Drop, UnitReturn]],
        vec![vec![Enter(MAX_DEPTH + 1), UnitReturn]],
    ];
    for blocks in should_fail {
        assert!(Executable::new(image(blocks)).is_err(), "expected failure");
    }
    let should_pass = [
        vec![
            vec![Const(0), Bind, Jump(1)],
            vec![Local(0), Print, UnitReturn],
        ],
        vec![vec![Const(0), Neg, Print, UnitReturn]],
        vec![vec![Jump(0)]],
    ];
    for (idx, blocks) in should_pass.iter().enumerate() {
        let result = Executable::new(image(blocks.clone()));
        if let Err(ref e) = result {
            std::eprintln!("DEBUG should_pass[{}] = {:?}", idx, e);
        }
        assert!(result.is_ok(), "expected success for case {}", idx);
    }
}
#[test]
fn verifier_rejects_branch_local_used_at_join() {
    use Op::*;
    let module = image(vec![
        vec![Const(2), Branch(1, 2)],
        vec![Const(0), BindAt(0), Jump(3)],
        vec![Jump(3)],
        vec![Local(0), Print, UnitReturn],
    ]);
    assert!(Executable::new(module).is_err());
}

#[test]
fn verifier_enforces_move_types_reinitialization_and_cfg_joins() {
    use Op::*;

    let unsupported = image(vec![vec![Const(0), Bind, Take(0), Drop, UnitReturn]]);
    assert!(Executable::new(unsupported).is_err());

    let mut use_after = image(vec![vec![
        Const(0),
        Bind,
        Take(0),
        Drop,
        Local(0),
        Drop,
        UnitReturn,
    ]]);
    use_after.constants[0] = Literal::Text("moved".into());
    assert!(Executable::new(use_after).is_err());

    let mut repeated = image(vec![vec![
        Const(0),
        Bind,
        Take(0),
        Drop,
        Take(0),
        Drop,
        UnitReturn,
    ]]);
    repeated.constants[0] = Literal::Text("moved".into());
    assert!(Executable::new(repeated).is_err());

    let mut reinitialized = image(vec![vec![
        Const(0),
        Bind,
        Take(0),
        Drop,
        Const(1),
        BindAt(0),
        Local(0),
        Print,
        UnitReturn,
    ]]);
    reinitialized.constants = vec![
        Literal::Text("first".into()),
        Literal::Text("second".into()),
    ];
    assert_eq!(
        Executable::new(reinitialized).unwrap().run().unwrap(),
        "second\n"
    );

    let mut joined = image(vec![
        vec![Const(0), Bind, Const(2), Branch(1, 2)],
        vec![Take(0), Drop, Jump(3)],
        vec![Jump(3)],
        vec![Local(0), Drop, UnitReturn],
    ]);
    joined.constants[0] = Literal::Text("moved".into());
    assert!(Executable::new(joined).is_err());
}

#[test]
fn malformed_move_indices_return_errors_instead_of_panicking() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use Op::*;
    let mut module = image(vec![vec![Const(0), Bind, Take(99), Drop, UnitReturn]]);
    module.constants[0] = Literal::Text("value".into());
    let result = catch_unwind(AssertUnwindSafe(|| {
        Executable(module).execute(Limits::default())
    }));
    assert!(result.is_ok());
    assert!(result.unwrap().is_err());
}

#[test]
fn malformed_runtime_indices_return_errors_instead_of_panicking() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let result = catch_unwind(AssertUnwindSafe(|| {
        Executable(image(vec![vec![Op::Local(99), Op::UnitReturn]])).execute(Limits::default())
    }));
    assert!(result.is_ok());
    assert!(result.unwrap().is_err());
}

#[test]
fn back_edge_spends_fuel() {
    let e = Executable::new(image(vec![vec![Op::Jump(0)]])).unwrap();
    let t = e
        .execute(Limits {
            instructions: 3,
            ..Limits::default()
        })
        .unwrap_err();
    assert_eq!(t.error.code, "E_LIMIT");
    assert_eq!(t.frames, [(0, 0, 0)]);
}
#[test]
fn truncated_and_mutated_wire() {
    let wire = Executable::new(image(vec![vec![Op::UnitReturn]]))
        .unwrap()
        .encode()
        .unwrap();
    for i in 0..wire.len() {
        assert!(Executable::decode(&wire[..i]).is_err());
    }
    for i in [0, 4, 5, 6, 10, wire.len() - 1] {
        let mut b = wire.clone();
        b[i] = 255;
        assert!(Executable::decode(&b).is_err());
    }
    let mut b = wire.clone();
    b.push(0);
    assert!(Executable::decode(&b).is_err());
    for i in 0..wire.len() {
        for bit in 0..8 {
            let mut b = wire.clone();
            b[i] ^= 1 << bit;
            if let Ok(e) = Executable::decode(&b) {
                assert_eq!(e.encode().unwrap(), b);
            }
        }
    }
}
#[test]
fn corrupt_mir_destination_is_rejected() {
    let mut m = Mir::from_ops(image(vec![vec![Op::Const(0), Op::Print, Op::UnitReturn]])).unwrap();
    m.0.functions[0].blocks[0][0].output = Some((0, Type::Bool));
    assert!(m.compile(true).is_err());
}

#[test]
fn extension_verifier_checks_shapes_layouts_and_propagation() {
    use Op::*;
    let invalid = [
        vec![Builtin(usize::MAX, 0), Drop, UnitReturn],
        vec![Builtin(1, 0), Drop, UnitReturn],
        vec![Const(0), Builtin(0, 2), Drop, UnitReturn],
        vec![Const(0), Data(99, 0, 1), Drop, UnitReturn],
        vec![Const(0), Data(0, usize::MAX, 1), Drop, UnitReturn],
        vec![Const(0), Data(0, 1, 1), Drop, UnitReturn],
        vec![Const(0), Data(1, 1, 1), Case(8, 9, 0), Drop, UnitReturn],
        vec![Const(0), TryBind, UnitReturn],
    ];
    for body in invalid {
        assert!(Mir::from_ops(image(vec![body])).is_err());
    }
}

fn derivative_image(index: i64) -> Module<Inst> {
    use crate::frontend::Builtin::{AdCell, AdFill};
    use Op::*;
    let mut module = image(vec![vec![
        Const(0),
        Const(0),
        Tensor(1, 2),
        Const(1),
        Builtin(AdFill as usize, 2),
        Const(2),
        Builtin(AdCell as usize, 2),
        Print,
        UnitReturn,
    ]]);
    module.constants = vec![
        Literal::Float(1.0_f64.to_bits()),
        Literal::Float((-0.0_f64).to_bits()),
        Literal::Int(index),
    ];
    module
}

#[test]
fn derivative_wire_roundtrip_preserves_fill_bits_and_charges_allocations() {
    let wire = Executable::new(derivative_image(1))
        .unwrap()
        .encode()
        .unwrap();
    assert_eq!(&wire[..6], b"MNBC\x03\x00");
    for legacy in [1, 2] {
        let mut bytes = wire.clone();
        bytes[4] = legacy;
        assert!(Executable::decode(&bytes).is_err());
    }
    let exe = Executable::decode(&wire).unwrap();
    assert_eq!(exe.encode().unwrap(), wire);
    let (result, stats) = exe.execute(Limits::default()).unwrap();
    assert_eq!(result, "-0.0\n");
    assert_eq!(stats.tensor_bytes, 32);
    assert_eq!(
        exe.execute(Limits {
            tensor_bytes: 31,
            ..Limits::default()
        })
        .unwrap_err()
        .error
        .code,
        "E_LIMIT"
    );
}

#[test]
fn derivative_cell_bounds_and_verifier_rejections() {
    use crate::frontend::Builtin::{AdCell, AdFill};
    for index in [-1, 2, i64::MAX] {
        let e = Executable::new(derivative_image(index))
            .unwrap()
            .run()
            .unwrap_err();
        assert_eq!(e.code, "E_AD_INDEX");
    }
    for wrong in [
        Op::Builtin(AdFill as usize, 1),
        Op::Builtin(AdCell as usize, 2),
        Op::Builtin(99, 2),
    ] {
        let mut module = derivative_image(0);
        module.functions[0].blocks[0][4].op = wrong;
        // External bytecode goes through decode and complete type verification.
        let raw = Executable(module).encode().unwrap();
        assert!(Executable::decode(&raw).is_err());
    }
    for name in [
        "AdFill",
        "AdCell",
        "std::tensor::AdFill",
        "std::tensor::AdCell",
    ] {
        assert!(crate::frontend::Builtin::named(name).is_none());
    }
}

#[cfg(feature = "mlir")]
#[test]
fn mlir_cfg_targets_and_budget_are_checked() {
    use Op::*;
    let mir = Mir::from_ops(image(vec![
        vec![Const(2), Branch(1, 2)],
        vec![Jump(3)],
        vec![Const(1), Print, Jump(3)],
        vec![UnitReturn],
    ]))
    .unwrap();
    let text = mir.mlir(|_| ("case.mn".into(), 1, 1)).unwrap();
    assert!(
        text.contains("cf.cond_br") && text.contains("^bb1, ^bb2") && text.contains("cf.br ^bb3")
    );
    assert_eq!(mir.compile(false).unwrap().run().unwrap(), "");
    let backward = Mir::from_ops(image(vec![vec![Jump(0)]])).unwrap();
    assert_eq!(
        backward.mlir(|_| unreachable!()).unwrap_err().code,
        "E_MLIR"
    );
    let mut too_large = vec![Statement; 512];
    too_large.push(UnitReturn);
    let huge = Mir::from_ops(image(vec![too_large])).unwrap();
    assert_eq!(huge.mlir(|_| unreachable!()).unwrap_err().code, "E_MLIR");
}

#[cfg(feature = "mlir")]
#[test]
fn mlir_rejects_while_backward_edge() {
    let program = crate::frontend::project::Sources::default()
        .parse(
            "fn main(){let mut i=0;while i < 2 {i=i+1;}print(i);}".to_owned(),
            |_| Err("unexpected external module".into()),
        )
        .unwrap();
    let mir = crate::engine::validate(&program).unwrap().mir().unwrap();
    assert_eq!(
        mir.mlir(|_| ("while.mn".into(), 1, 1)).unwrap_err().code,
        "E_MLIR"
    );
}

#[cfg(feature = "mlir")]
#[test]
fn mlir_emission_requires_consistent_mir() {
    let mut mir =
        Mir::from_ops(image(vec![vec![Op::Const(0), Op::Print, Op::UnitReturn]])).unwrap();
    mir.0.functions[0].blocks[0][0].output = None;
    assert_eq!(mir.mlir(|_| unreachable!()).unwrap_err().code, "E_BYTECODE");
}

/// The source frontend currently expresses match as Case. These fixtures additionally
/// exercise the explicit forward block edges of hand-constructed, verified MIR.
#[cfg(feature = "mlir")]
#[test]
#[ignore = "requires the pinned MLIR tools and the conformance runtime library"]
fn mlir_cfg_runner_differential() {
    use std::io::Write as _;
    use std::process::{Command, Stdio};
    use Op::*;
    let tool_dir = std::path::PathBuf::from(std::env::var_os("MN_MLIR_TOOLS").unwrap());
    let runtime = std::env::var("MN_MLIR_RUNNER_LIB").unwrap();
    let pipe = |cmd: &mut Command, input: &[u8]| {
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(input).unwrap();
        let result = child.wait_with_output().unwrap();
        assert!(result.status.success());
        result.stdout
    };
    for comparison in [Eq, Lt] {
        let mir = Mir::from_ops(image(vec![
            vec![
                Const(0),
                Const(1),
                comparison,
                Const(2),
                And,
                Not,
                Branch(1, 2),
            ],
            vec![Const(0), Print, Jump(3)],
            vec![Const(1), Print, Jump(3)],
            vec![UnitReturn],
        ]))
        .unwrap();
        let expected = mir.compile(false).unwrap().run().unwrap();
        let raw = mir.mlir(|_| ("cfg.mn".into(), 1, 1)).unwrap();
        let llvm = pipe(
            Command::new(tool_dir.join("mlir-opt")).args([
                "--verify-each",
                "--convert-scf-to-cf",
                "--convert-arith-to-llvm",
                "--convert-func-to-llvm",
                "--convert-cf-to-llvm",
                "--reconcile-unrealized-casts",
            ]),
            raw.as_bytes(),
        );
        let output = pipe(
            Command::new(tool_dir.join("mlir-cpu-runner")).args([
                "-e",
                "mn_entry",
                "-entry-point-result=void",
                &format!("-shared-libs={runtime}"),
            ]),
            &llvm,
        );
        assert_eq!(output, expected.as_bytes());
    }
}

#[test]
fn vm_charge_tensor_output_only_not_input_sum() {
    use crate::frontend::Builtin::{AdFill, Dyn, Reshape, Set, Transpose};
    use Op::*;

    // Float constants: 0=1.0, 1=2.0, 2=42.0(fill), 3=0(int index)
    let pool = || {
        vec![
            Literal::Float(1.0_f64.to_bits()),
            Literal::Float(2.0_f64.to_bits()),
            Literal::Float(42.0_f64.to_bits()),
            Literal::Int(0),
        ]
    };

    // Test 1: Tensor(2,2) itself charges 32 bytes (4 cells * 8).
    let base = image(vec![vec![
        Const(0),
        Const(1),
        Const(0),
        Const(1),
        Tensor(2, 2),
        Drop,
        UnitReturn,
    ]]);
    let mut base = base;
    base.constants = pool();
    let exe = Executable::new(base).unwrap();
    let (_, stats) = exe.execute(Limits::default()).unwrap();
    assert_eq!(stats.tensor_bytes, 32, "Tensor literal charges its cells");

    // Test 2: Transpose(Tensor) materializes a new Tensor - charges output.
    let transpose_module = image(vec![vec![
        Const(0),
        Const(1),
        Const(0),
        Const(1),
        Tensor(2, 2),
        Builtin(Transpose as usize, 1),
        Drop,
        UnitReturn,
    ]]);
    let mut transpose_module = transpose_module;
    transpose_module.constants = pool();
    let exe = Executable::new(transpose_module).unwrap();
    let (_, stats) = exe.execute(Limits::default()).unwrap();
    assert_eq!(
        stats.tensor_bytes, 64,
        "Transpose(Tensor) charges output cells (32 literal + 32 output)"
    );

    // Test 3: Set(Dyn, Int, Float) charges output cells.
    // Dyn(Tensor) charges 32, Set charges 32 more.
    let set_module = image(vec![vec![
        Const(0),
        Const(1),
        Const(0),
        Const(1),
        Tensor(2, 2),
        Builtin(Dyn as usize, 1),
        Const(3),
        Const(2),
        Builtin(Set as usize, 3),
        Drop,
        UnitReturn,
    ]]);
    let mut set_module = set_module;
    set_module.constants = pool();
    let exe = Executable::new(set_module).unwrap();
    let (_, stats) = exe.execute(Limits::default()).unwrap();
    assert_eq!(
        stats.tensor_bytes, 96,
        "Set charges output (32 Tensor + 32 Dyn + 32 Set)"
    );

    // Test 4: Dyn(Tensor) charges output cells.
    let dyn_module = image(vec![vec![
        Const(0),
        Const(1),
        Const(0),
        Const(1),
        Tensor(2, 2),
        Builtin(Dyn as usize, 1),
        Drop,
        UnitReturn,
    ]]);
    let mut dyn_module = dyn_module;
    dyn_module.constants = pool();
    let exe = Executable::new(dyn_module).unwrap();
    let (_, stats) = exe.execute(Limits::default()).unwrap();
    assert_eq!(
        stats.tensor_bytes, 64,
        "Dyn charges output (32 Tensor + 32 Dyn)"
    );

    // Test 5: AdFill(Tensor, Float) charges output cells.
    let adfill_module = image(vec![vec![
        Const(0),
        Const(1),
        Const(0),
        Const(1),
        Tensor(2, 2),
        Const(2),
        Builtin(AdFill as usize, 2),
        Drop,
        UnitReturn,
    ]]);
    let mut adfill_module = adfill_module;
    adfill_module.constants = pool();
    let exe = Executable::new(adfill_module).unwrap();
    let (_, stats) = exe.execute(Limits::default()).unwrap();
    assert_eq!(
        stats.tensor_bytes, 64,
        "AdFill charges output (32 Tensor + 32 AdFill)"
    );

    // Test 6: Reshape on non-contiguous Dyn charges; contiguous does not.
    // Transpose(Dyn) is a view (0 charge beyond Dyn), then Reshape materializes.
    let reshape_module = image(vec![vec![
        Const(0),
        Const(1),
        Const(0),
        Const(1),
        Tensor(2, 2),
        Builtin(Dyn as usize, 1),
        Builtin(Transpose as usize, 1),
        Const(0),
        Const(1),
        Const(0),
        Const(1),
        Tensor(2, 2),
        Builtin(Dyn as usize, 1),
        Builtin(Reshape as usize, 2),
        Drop,
        UnitReturn,
    ]]);
    let mut reshape_module = reshape_module;
    reshape_module.constants = pool();
    let exe = Executable::new(reshape_module).unwrap();
    let (_, stats) = exe.execute(Limits::default()).unwrap();
    assert_eq!(
        stats.tensor_bytes, 160,
        "Reshape non-contiguous charges (32 Tensor + 32 Dyn + 32 Tensor + 32 Dyn + 32 Reshape)"
    );

    // Test 7: Binary Add(Tensor,Tensor) charges output only (inputs already charged).
    let add_module = image(vec![vec![
        Const(0),
        Const(1),
        Const(0),
        Const(1),
        Tensor(2, 2),
        Const(0),
        Const(1),
        Const(0),
        Const(1),
        Tensor(2, 2),
        Add,
        Drop,
        UnitReturn,
    ]]);
    let mut add_module = add_module;
    add_module.constants = pool();
    let exe = Executable::new(add_module).unwrap();
    let (_, stats) = exe.execute(Limits::default()).unwrap();
    assert_eq!(
        stats.tensor_bytes, 96,
        "Add charges output (32+32 literals + 32 output)"
    );

    // Test 8: Limit enforcement - tensor_bytes budget exceeded.
    let limited = Limits {
        tensor_bytes: 31,
        ..Limits::default()
    };
    let limit_module = image(vec![vec![
        Const(0),
        Const(1),
        Const(0),
        Const(1),
        Tensor(2, 2),
        Drop,
        UnitReturn,
    ]]);
    let mut limit_module = limit_module;
    limit_module.constants = pool();
    let exe = Executable::new(limit_module).unwrap();
    let err = exe.execute(limited).unwrap_err();
    assert_eq!(err.error.code, "E_LIMIT");
    assert!(err.error.detail.contains("tensor allocation budget"));
}
