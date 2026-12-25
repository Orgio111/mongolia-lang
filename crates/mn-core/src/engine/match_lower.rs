//! Lowering of `MatchValue` (Option/Result exhaustive match) and `MatchBits` (BitSlice)
//! into verified HIR `End::If` + temporary slots so ZERO new bytecode opcodes are needed.
use super::autodiff::Requests;
use super::checker::{infer, require_type};
use super::hir::{Block, End, Node, Op, Statement};
use super::{error, Signatures};
use crate::frontend::{
    BitMatchArm, BitSegment, Builtin, Error, Expr, MatchValueArm, Span, Type, ValuePattern,
};
use std::collections::{BTreeSet, HashMap};

fn default_value_node(ty: &Type, span: Span) -> Result<Node, Error> {
    let op = match ty {
        Type::I64 => Op::Int(0),
        Type::F64 => Op::Float(0.0f64.to_bits()),
        Type::Bool => Op::Bool(false),
        Type::String => Op::Str(String::new()),
        Type::VectorU8 => Op::Builtin(Builtin::ByteVec, 0),
        Type::OptionI64 => Op::Builtin(Builtin::NoneInt, 0),
        _ => {
            return Err(error(
                &span,
                "E_TYPE",
                format!("unsupported match arm result type {ty:?}"),
            ))
        }
    };
    Ok(Node {
        op,
        ty: ty.clone(),
        span,
    })
}

fn push_bind(
    out: &mut Vec<Statement>,
    next_slot: &mut usize,
    ops: Vec<Node>,
    span: Span,
) -> Result<usize, Error> {
    let slot = *next_slot;
    *next_slot = next_slot
        .checked_add(1)
        .ok_or_else(|| error(&span, "E_LIMIT", "local slot limit exceeded"))?;
    out.push(Statement {
        ops,
        end: End::Bind(slot, None),
    });
    Ok(slot)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_match_value<'a>(
    scrutinee: &'a Expr,
    arms: &'a [MatchValueArm],
    span: Span,
    env: &HashMap<&'a str, (usize, Type, bool)>,
    signatures: &Signatures<'a>,
    requests: &mut Requests,
    moved: &mut BTreeSet<usize>,
    next_slot: &mut usize,
    preamble: &mut Vec<Statement>,
    depth: usize,
) -> Result<(Op, Type), Error> {
    let mut s_ops = Vec::new();
    let s_ty = infer(
        scrutinee,
        env,
        signatures,
        requests,
        moved,
        &mut s_ops,
        depth + 1,
    )?;
    if !matches!(s_ty, Type::OptionI64 | Type::ResultI64) {
        return Err(error(
            &span,
            "E_TYPE",
            format!("match requires Option or Result, found {s_ty:?}"),
        ));
    }

    // Validate exhaustiveness strictly.
    let (mut has_a, mut has_b) = (false, false);
    let mut arm_a: Option<&MatchValueArm> = None;
    let mut arm_b: Option<&MatchValueArm> = None;
    for arm in arms {
        match (&s_ty, &arm.pattern) {
            (Type::OptionI64, ValuePattern::Some(_)) if !has_a => {
                has_a = true;
                arm_a = Some(arm);
            }
            (Type::OptionI64, ValuePattern::None) if !has_b => {
                has_b = true;
                arm_b = Some(arm);
            }
            (Type::ResultI64, ValuePattern::Ok(_)) if !has_a => {
                has_a = true;
                arm_a = Some(arm);
            }
            (Type::ResultI64, ValuePattern::Err(_)) if !has_b => {
                has_b = true;
                arm_b = Some(arm);
            }
            _ => {
                return Err(error(
                    &arm.span,
                    "E_EXHAUSTIVE",
                    "duplicate or mismatched Option/Result match arm",
                ))
            }
        }
    }
    let (Some(a_arm), Some(b_arm)) = (arm_a, arm_b) else {
        return Err(error(
            &span,
            "E_EXHAUSTIVE",
            "non-exhaustive match: both Some/None or Ok/Err arms are required",
        ));
    };

    let scrut_slot = push_bind(preamble, next_slot, s_ops, scrutinee.span)?;

    // Determine arm result type using dry-run check first so res_slot can be allocated before If.
    let mut then_env = env.clone();
    let mut else_env = env.clone();
    let a_bind = match &a_arm.pattern {
        ValuePattern::Some(n) | ValuePattern::Ok(n) => Some(n.as_str()),
        _ => None,
    };
    let b_bind = match &b_arm.pattern {
        ValuePattern::Err(n) => Some(n.as_str()),
        _ => None,
    };

    // Peek arm types via temporary slot indices (not emitted yet).
    let mut probe_ops = Vec::new();
    let mut probe_moved = moved.clone();
    let mut probe_env_a = then_env.clone();
    let dummy_slot = *next_slot;
    if let Some(name) = a_bind {
        probe_env_a.insert(name, (dummy_slot, Type::I64, false));
    }
    let ty_a = infer(
        &a_arm.body,
        &probe_env_a,
        signatures,
        requests,
        &mut probe_moved,
        &mut probe_ops,
        depth + 1,
    )?;
    probe_ops.clear();
    let mut probe_env_b = else_env.clone();
    if let Some(name) = b_bind {
        probe_env_b.insert(name, (dummy_slot, Type::I64, false));
    }
    let ty_b = infer(
        &b_arm.body,
        &probe_env_b,
        signatures,
        requests,
        &mut probe_moved,
        &mut probe_ops,
        depth + 1,
    )?;
    require_type(&ty_b, &ty_a, &b_arm.span)?;

    let res_slot = push_bind(
        preamble,
        next_slot,
        vec![default_value_node(&ty_a, span)?],
        span,
    )?;

    // Emit then block (Some / Ok).
    let mut then_stmts = Vec::new();
    if let Some(name) = a_bind {
        let extract_ops = if s_ty == Type::OptionI64 {
            vec![
                Node {
                    op: Op::Read(scrut_slot),
                    ty: s_ty.clone(),
                    span: a_arm.span,
                },
                Node {
                    op: Op::Int(0),
                    ty: Type::I64,
                    span: a_arm.span,
                },
                Node {
                    op: Op::Builtin(Builtin::Unwrap, 2),
                    ty: Type::I64,
                    span: a_arm.span,
                },
            ]
        } else {
            vec![
                Node {
                    op: Op::Read(scrut_slot),
                    ty: s_ty.clone(),
                    span: a_arm.span,
                },
                Node {
                    op: Op::Int(0),
                    ty: Type::I64,
                    span: a_arm.span,
                },
                Node {
                    op: Op::Builtin(Builtin::Recover, 2),
                    ty: Type::I64,
                    span: a_arm.span,
                },
            ]
        };
        let b_slot = push_bind(&mut then_stmts, next_slot, extract_ops, a_arm.span)?;
        then_env.insert(name, (b_slot, Type::I64, false));
    }
    let mut body_a_ops = Vec::new();
    infer(
        &a_arm.body,
        &then_env,
        signatures,
        requests,
        moved,
        &mut body_a_ops,
        depth + 1,
    )?;
    then_stmts.push(Statement {
        ops: body_a_ops,
        end: End::AssignTo(res_slot),
    });

    // Emit else block (None / Err).
    let mut else_stmts = Vec::new();
    if let Some(name) = b_bind {
        let err_ops = vec![
            Node {
                op: Op::Read(scrut_slot),
                ty: s_ty.clone(),
                span: b_arm.span,
            },
            Node {
                op: Op::Builtin(Builtin::ErrorCode, 1),
                ty: Type::OptionI64,
                span: b_arm.span,
            },
            Node {
                op: Op::Int(0),
                ty: Type::I64,
                span: b_arm.span,
            },
            Node {
                op: Op::Builtin(Builtin::Unwrap, 2),
                ty: Type::I64,
                span: b_arm.span,
            },
        ];
        let b_slot = push_bind(&mut else_stmts, next_slot, err_ops, b_arm.span)?;
        else_env.insert(name, (b_slot, Type::I64, false));
    }
    let mut body_b_ops = Vec::new();
    infer(
        &b_arm.body,
        &else_env,
        signatures,
        requests,
        moved,
        &mut body_b_ops,
        depth + 1,
    )?;
    else_stmts.push(Statement {
        ops: body_b_ops,
        end: End::AssignTo(res_slot),
    });

    let cond_op = if s_ty == Type::OptionI64 {
        Builtin::IsSome
    } else {
        Builtin::IsOk
    };
    preamble.push(Statement {
        ops: vec![
            Node {
                op: Op::Read(scrut_slot),
                ty: s_ty,
                span,
            },
            Node {
                op: Op::Builtin(cond_op, 1),
                ty: Type::Bool,
                span,
            },
        ],
        end: End::If {
            then_block: Box::new(Block {
                statements: then_stmts,
                span: a_arm.span,
            }),
            else_block: Some(Box::new(Block {
                statements: else_stmts,
                span: b_arm.span,
            })),
        },
    });
    Ok((Op::Read(res_slot), ty_a))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_match_bits<'a>(
    scrutinee: &'a Expr,
    arms: &'a [BitMatchArm],
    span: Span,
    env: &HashMap<&'a str, (usize, Type, bool)>,
    signatures: &Signatures<'a>,
    requests: &mut Requests,
    moved: &mut BTreeSet<usize>,
    next_slot: &mut usize,
    preamble: &mut Vec<Statement>,
    depth: usize,
) -> Result<(Op, Type), Error> {
    let mut s_ops = Vec::new();
    let s_ty = infer(
        scrutinee,
        env,
        signatures,
        requests,
        moved,
        &mut s_ops,
        depth + 1,
    )?;
    if s_ty != Type::VectorU8 {
        return Err(error(
            &scrutinee.span,
            "E_TYPE",
            format!("match_bits requires BitSlice / Vec<u8>, found {s_ty:?}"),
        ));
    }
    let Some(wildcard_idx) = arms.iter().position(|a| a.segments.is_none()) else {
        return Err(error(
            &span,
            "E_EXHAUSTIVE",
            "match_bits requires a wildcard '_' fallback arm",
        ));
    };
    let wildcard_arm = &arms[wildcard_idx];
    let pattern_arms: Vec<&BitMatchArm> = arms.iter().filter(|a| a.segments.is_some()).collect();

    let scrut_slot = push_bind(preamble, next_slot, s_ops, scrutinee.span)?;

    // Infer common result type from wildcard arm first.
    let mut probe_ops = Vec::new();
    let mut probe_moved = moved.clone();
    let res_ty = infer(
        &wildcard_arm.body,
        env,
        signatures,
        requests,
        &mut probe_moved,
        &mut probe_ops,
        depth + 1,
    )?;

    let res_slot = push_bind(
        preamble,
        next_slot,
        vec![default_value_node(&res_ty, span)?],
        span,
    )?;
    let matched_slot = push_bind(
        preamble,
        next_slot,
        vec![Node {
            op: Op::Bool(false),
            ty: Type::Bool,
            span,
        }],
        span,
    )?;

    for arm in pattern_arms {
        let segs = arm.segments.as_ref().expect("filtered");
        let mut bit_cursor: usize = 0;
        let mut min_bits: usize = 0;
        for seg in segs {
            match seg {
                BitSegment::Literal { bits, .. } | BitSegment::Bind { bits, .. } => {
                    min_bits = min_bits
                        .checked_add(*bits)
                        .ok_or_else(|| error(&arm.span, "E_LIMIT", "bit pattern too wide"))?;
                }
                BitSegment::TailBytes { .. } => {
                    if !min_bits.is_multiple_of(8) {
                        return Err(error(
                            &arm.span,
                            "E_PARSE",
                            ":bytes tail must start on an 8-bit boundary",
                        ));
                    }
                }
            }
        }
        let min_bytes = min_bits.div_ceil(8);

        // Guard: !matched && len(scrut) >= min_bytes
        let mut cond_ops = vec![
            Node {
                op: Op::Read(matched_slot),
                ty: Type::Bool,
                span: arm.span,
            },
            Node {
                op: Op::Not,
                ty: Type::Bool,
                span: arm.span,
            },
            Node {
                op: Op::Read(scrut_slot),
                ty: Type::VectorU8,
                span: arm.span,
            },
            Node {
                op: Op::Builtin(Builtin::Length, 1),
                ty: Type::I64,
                span: arm.span,
            },
            Node {
                op: Op::Int(min_bytes as i64),
                ty: Type::I64,
                span: arm.span,
            },
            Node {
                op: Op::Binary('g'),
                ty: Type::Bool,
                span: arm.span,
            },
            Node {
                op: Op::Binary('&'),
                ty: Type::Bool,
                span: arm.span,
            },
        ];
        // Conjoin all literal segment equality checks.
        let mut lit_cursor = 0usize;
        for seg in segs {
            match seg {
                BitSegment::Literal { value, bits } => {
                    cond_ops.extend([
                        Node {
                            op: Op::Read(scrut_slot),
                            ty: Type::VectorU8,
                            span: arm.span,
                        },
                        Node {
                            op: Op::Int(lit_cursor as i64),
                            ty: Type::I64,
                            span: arm.span,
                        },
                        Node {
                            op: Op::Int(*bits as i64),
                            ty: Type::I64,
                            span: arm.span,
                        },
                        Node {
                            op: Op::Builtin(Builtin::BitExtract, 3),
                            ty: Type::OptionI64,
                            span: arm.span,
                        },
                        Node {
                            op: Op::Int(-1),
                            ty: Type::I64,
                            span: arm.span,
                        },
                        Node {
                            op: Op::Builtin(Builtin::Unwrap, 2),
                            ty: Type::I64,
                            span: arm.span,
                        },
                        Node {
                            op: Op::Int(*value),
                            ty: Type::I64,
                            span: arm.span,
                        },
                        Node {
                            op: Op::Binary('='),
                            ty: Type::Bool,
                            span: arm.span,
                        },
                        Node {
                            op: Op::Binary('&'),
                            ty: Type::Bool,
                            span: arm.span,
                        },
                    ]);
                    lit_cursor += *bits;
                }
                BitSegment::Bind { bits, .. } => lit_cursor += *bits,
                BitSegment::TailBytes { .. } => {}
            }
        }

        let mut then_stmts = Vec::new();
        let mut arm_env = env.clone();
        for seg in segs {
            match seg {
                BitSegment::Literal { bits, .. } => bit_cursor += *bits,
                BitSegment::Bind { name, bits } => {
                    let b_slot = push_bind(
                        &mut then_stmts,
                        next_slot,
                        vec![
                            Node {
                                op: Op::Read(scrut_slot),
                                ty: Type::VectorU8,
                                span: arm.span,
                            },
                            Node {
                                op: Op::Int(bit_cursor as i64),
                                ty: Type::I64,
                                span: arm.span,
                            },
                            Node {
                                op: Op::Int(*bits as i64),
                                ty: Type::I64,
                                span: arm.span,
                            },
                            Node {
                                op: Op::Builtin(Builtin::BitExtract, 3),
                                ty: Type::OptionI64,
                                span: arm.span,
                            },
                            Node {
                                op: Op::Int(0),
                                ty: Type::I64,
                                span: arm.span,
                            },
                            Node {
                                op: Op::Builtin(Builtin::Unwrap, 2),
                                ty: Type::I64,
                                span: arm.span,
                            },
                        ],
                        arm.span,
                    )?;
                    arm_env.insert(name.as_str(), (b_slot, Type::I64, false));
                    bit_cursor += *bits;
                }
                BitSegment::TailBytes { name } => {
                    let byte_off = (bit_cursor / 8) as i64;
                    let b_slot = push_bind(
                        &mut then_stmts,
                        next_slot,
                        vec![
                            Node {
                                op: Op::Read(scrut_slot),
                                ty: Type::VectorU8,
                                span: arm.span,
                            },
                            Node {
                                op: Op::Int(byte_off),
                                ty: Type::I64,
                                span: arm.span,
                            },
                            Node {
                                op: Op::Builtin(Builtin::BitSliceTail, 2),
                                ty: Type::VectorU8,
                                span: arm.span,
                            },
                        ],
                        arm.span,
                    )?;
                    arm_env.insert(name.as_str(), (b_slot, Type::VectorU8, false));
                }
            }
        }
        let mut arm_body_ops = Vec::new();
        let arm_ty = infer(
            &arm.body,
            &arm_env,
            signatures,
            requests,
            moved,
            &mut arm_body_ops,
            depth + 1,
        )?;
        require_type(&arm_ty, &res_ty, &arm.span)?;
        then_stmts.push(Statement {
            ops: arm_body_ops,
            end: End::AssignTo(res_slot),
        });
        then_stmts.push(Statement {
            ops: vec![Node {
                op: Op::Bool(true),
                ty: Type::Bool,
                span: arm.span,
            }],
            end: End::AssignTo(matched_slot),
        });

        preamble.push(Statement {
            ops: cond_ops,
            end: End::If {
                then_block: Box::new(Block {
                    statements: then_stmts,
                    span: arm.span,
                }),
                else_block: None,
            },
        });
    }

    // Wildcard fallback if no prior arm matched.
    let mut w_ops = Vec::new();
    let w_ty = infer(
        &wildcard_arm.body,
        env,
        signatures,
        requests,
        moved,
        &mut w_ops,
        depth + 1,
    )?;
    require_type(&w_ty, &res_ty, &wildcard_arm.span)?;
    preamble.push(Statement {
        ops: vec![
            Node {
                op: Op::Read(matched_slot),
                ty: Type::Bool,
                span: wildcard_arm.span,
            },
            Node {
                op: Op::Not,
                ty: Type::Bool,
                span: wildcard_arm.span,
            },
        ],
        end: End::If {
            then_block: Box::new(Block {
                statements: vec![Statement {
                    ops: w_ops,
                    end: End::AssignTo(res_slot),
                }],
                span: wildcard_arm.span,
            }),
            else_block: None,
        },
    });

    Ok((Op::Read(res_slot), res_ty))
}
