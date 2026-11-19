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
    for blocks in [
        vec![vec![]],
        vec![vec![Jump(1)]],
        vec![vec![Const(0), Branch(0, 0)]],
        vec![vec![Print, UnitReturn]],
        vec![vec![Local(0), Drop, UnitReturn]],
        vec![
            vec![Const(0), Bind, Jump(1)],
            vec![Local(0), Print, UnitReturn],
        ],
        vec![vec![Call(1, 0), Drop, UnitReturn]],
        vec![vec![Const(99), Drop, UnitReturn]],
        vec![vec![Const(0), Return]],
        vec![vec![Const(0), UnitReturn]],
        vec![vec![Const(2), Neg, Print, UnitReturn]],
        vec![vec![Jump(0), UnitReturn]],
        vec![vec![Tensor(usize::MAX, 2), Drop, UnitReturn]],
        vec![vec![Enter(MAX_DEPTH + 1), UnitReturn]],
    ] {
        assert!(Executable::new(image(blocks)).is_err());
    }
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
        vec![Const(0), Data(99, 0), Drop, UnitReturn],
        vec![Const(0), Data(0, usize::MAX), Drop, UnitReturn],
        vec![Const(0), Data(0, 1), Drop, UnitReturn],
        vec![Const(0), Data(1, 1), Case(8, 9, 0), Drop, UnitReturn],
        vec![Const(0), TryBind, UnitReturn],
    ];
    for body in invalid {
        assert!(Mir::from_ops(image(vec![body])).is_err());
    }
}
