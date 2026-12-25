use super::autodiff::Requests;
use super::hir::{Block, Body, End, Module, Node, Op, Statement};
use super::{area, error, tensor, CheckedProgram, Signatures, MAX_DEPTH};
use crate::frontend::{Error, Expr, ExprKind, Program, Span, Stmt, Type};
use std::collections::{BTreeSet, HashMap};
/// Check a program without retaining its validated view.
pub fn check(program: &Program) -> Result<(), Error> {
    validate(program).map(|_| ())
}

/// Resolve signatures and validate every function exactly once for this view.
pub fn validate(program: &Program) -> Result<CheckedProgram<'_>, Error> {
    let (signatures, mut hir, requests) = lower(program)?;
    let derivatives = requests.materialize(&mut hir, &signatures)?;
    hir.verify()?;
    Ok(CheckedProgram {
        signatures,
        derivatives,
        hir,
    })
}
fn lower(program: &Program) -> Result<(Signatures<'_>, Module, Requests), Error> {
    let mut signatures = HashMap::new();
    for (i, function) in program.iter().enumerate() {
        // Program is also a public Rust AST; reserve the generated namespace there.
        if function.name.starts_with("$ad:") {
            return Err(error(
                &function.span,
                "E_AD",
                "reserved derivative function name",
            ));
        }
        if signatures
            .insert(function.name.as_str(), (i, function))
            .is_some()
        {
            return Err(error(
                &function.span,
                "E_DUPLICATE",
                format!("duplicate function {}", function.name),
            ));
        }
    }
    let empty = Span { start: 0, end: 0 };
    let &(entry, main) = signatures
        .get("main")
        .ok_or_else(|| error(&empty, "E_MAIN", "missing main function"))?;
    if !main.params.is_empty() || main.result != Type::Unit {
        return Err(error(
            &main.span,
            "E_MAIN",
            "main must have no parameters and return unit",
        ));
    }
    let mut functions = Vec::with_capacity(program.len());
    let mut requests = Requests::default();
    for function in program {
        functions.push(lower_body(function, &signatures, &mut requests)?);
    }
    Ok((signatures, Module { entry, functions }, requests))
}

pub(super) fn lower_body(
    function: &crate::frontend::Function,
    signatures: &Signatures<'_>,
    requests: &mut Requests,
) -> Result<Body, Error> {
    let mut env = HashMap::new();
    for (slot, (name, ty)) in function.params.iter().enumerate() {
        validate_type(ty, &function.span)?;
        if env
            .insert(name.as_str(), (slot, ty.clone(), false))
            .is_some()
        {
            return Err(error(
                &function.span,
                "E_DUPLICATE",
                format!("duplicate parameter {name}"),
            ));
        }
    }
    validate_type(&function.result, &function.span)?;
    if function.meta.ad_attr == Some(crate::frontend::AdAttr::Grad)
        && (!matches!(function.result, Type::F64 | Type::Tensor(..))
            || !function
                .params
                .iter()
                .all(|(_, t)| matches!(t, Type::F64 | Type::Tensor(..))))
    {
        return Err(error(
            &function.span,
            "E_AD",
            "@grad functions require f64 or static rank-2 tensor types",
        ));
    }
    if function.meta.is_extern_decl {
        return Ok(Body {
            params: function.params.iter().map(|(_, t)| t.clone()).collect(),
            result: function.result.clone(),
            span: function.span,
            statements: Vec::new(),
            is_extern_decl: true,
            ad_attr: function.meta.ad_attr,
        });
    }
    let mut next_slot = function.params.len();
    let mut moved = BTreeSet::new();
    let req_before = requests.len();
    let (block, can_fall_through) = lower_block(
        &function.body,
        function.result.clone(),
        signatures,
        requests,
        &env,
        &mut next_slot,
        &mut moved,
        0,
        function.span,
    )?;
    if function.meta.ad_attr == Some(crate::frontend::AdAttr::NoGrad) && requests.len() > req_before
    {
        return Err(error(
            &function.span,
            "E_AD",
            "cannot invoke grad/jvp/vjp inside a @no_grad function",
        ));
    }
    if can_fall_through && function.result != Type::Unit {
        return Err(error(
            &function.span,
            "E_RETURN",
            "non-unit function must return a value on every path",
        ));
    }
    Ok(Body {
        params: function.params.iter().map(|(_, t)| t.clone()).collect(),
        result: function.result.clone(),
        span: function.span,
        statements: block.statements,
        is_extern_decl: false,
        ad_attr: function.meta.ad_attr,
    })
}

#[allow(clippy::too_many_arguments)]
fn lower_block<'a>(
    source: &'a [Stmt],
    result: Type,
    signatures: &Signatures<'_>,
    requests: &mut Requests,
    parent: &HashMap<&'a str, (usize, Type, bool)>,
    next_slot: &mut usize,
    moved: &mut BTreeSet<usize>,
    loop_depth: usize,
    span: Span,
) -> Result<(Block, bool), Error> {
    let mut env = parent.clone();
    let mut declared = std::collections::BTreeSet::new();
    let mut statements = Vec::with_capacity(source.len());
    let mut can_fall_through = true;
    for statement in source {
        if !can_fall_through {
            return Err(error(
                &span,
                "E_UNREACHABLE",
                "statement after a non-fallthrough control path",
            ));
        }
        let mut ops = Vec::new();
        let (end, falls) = match statement {
            Stmt::TryLet(name, annotation, expr)
            | Stmt::Let(name, annotation, expr)
            | Stmt::MutLet(name, annotation, expr)
            | Stmt::PlacedLet {
                name,
                ty: annotation,
                expr,
                ..
            } => {
                let (mutable, placement) = match statement {
                    Stmt::MutLet(..) => (true, crate::frontend::Placement::Default),
                    Stmt::PlacedLet {
                        mutable, placement, ..
                    } => (*mutable, *placement),
                    _ => (false, crate::frontend::Placement::Default),
                };
                let mut preamble = Vec::new();
                let inferred = match &expr.kind {
                    ExprKind::MatchValue(scrut, arms) => {
                        let (op, ty) = super::match_lower::lower_match_value(
                            scrut,
                            arms,
                            expr.span,
                            &env,
                            signatures,
                            requests,
                            moved,
                            next_slot,
                            &mut preamble,
                            0,
                        )?;
                        ops.push(Node {
                            op,
                            ty: ty.clone(),
                            span: expr.span,
                        });
                        ty
                    }
                    ExprKind::MatchBits(scrut, arms) => {
                        let (op, ty) = super::match_lower::lower_match_bits(
                            scrut,
                            arms,
                            expr.span,
                            &env,
                            signatures,
                            requests,
                            moved,
                            next_slot,
                            &mut preamble,
                            0,
                        )?;
                        ops.push(Node {
                            op,
                            ty: ty.clone(),
                            span: expr.span,
                        });
                        ty
                    }
                    _ => infer(expr, &env, signatures, requests, moved, &mut ops, 0)?,
                };
                statements.extend(preamble);
                let propagate = matches!(statement, Stmt::TryLet(..));
                let mut ty = if propagate {
                    if inferred != result || !matches!(inferred, Type::ResultI64 | Type::OptionI64)
                    {
                        return Err(error(
                            &expr.span,
                            "E_TYPE",
                            "propagation requires a matching Option or Result return type",
                        ));
                    }
                    Type::I64
                } else {
                    inferred
                };
                if let Some(expected) = annotation {
                    validate_type(expected, &expr.span)?;
                    if &ty != expected && literal_coercible(&ty, expected) {
                        if matches!(
                            &expr.kind,
                            ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Neg(_)
                        ) {
                            validate_literal_range(expr, expected, &expr.span)?;
                            ops.push(Node {
                                op: Op::Cast(expected.clone()),
                                ty: expected.clone(),
                                span: expr.span,
                            });
                            ty = expected.clone();
                        } else if propagate {
                            return Err(error(
                                &expr.span,
                                "E_TYPE",
                                "propagation binding type must match the payload type",
                            ));
                        } else {
                            return Err(error(
                                &expr.span,
                                "E_TYPE",
                                format!(
                                    "expected {expected:?}, found {ty:?}; use an explicit cast"
                                ),
                            ));
                        }
                    } else {
                        require_type(&ty, expected, &expr.span)?;
                        if !propagate {
                            push_narrow_cast(&mut ops, expected, expr.span);
                        } else if *expected != Type::I64 {
                            return Err(error(
                                &expr.span,
                                "E_TYPE",
                                "propagation binding type must match the payload type",
                            ));
                        }
                    }
                }
                match placement {
                    crate::frontend::Placement::Gpu
                        if matches!(
                            ty,
                            Type::String | Type::MapI64 | Type::MapStrI64 | Type::SetI64
                        ) =>
                    {
                        return Err(error(
                            &expr.span,
                            "E_ALLOCATOR",
                            format!("@gpu placement does not support {ty:?}"),
                        ));
                    }
                    crate::frontend::Placement::Stack => {
                        let too_large = matches!(
                            ty,
                            Type::TensorDyn | Type::MapI64 | Type::MapStrI64 | Type::SetI64
                        ) || matches!(
                            ty,
                            Type::Tensor(r, c) | Type::TensorBF16(r, c) | Type::TensorFP16(r, c)
                                if r.saturating_mul(c) > 256
                        );
                        if too_large {
                            return Err(error(
                                &expr.span,
                                "E_ALLOCATOR",
                                format!("@stack placement rejects large or dynamic type {ty:?}"),
                            ));
                        }
                    }
                    _ => {}
                }
                if !declared.insert(name.as_str()) {
                    return Err(error(
                        &expr.span,
                        "E_DUPLICATE",
                        format!("duplicate binding {name}"),
                    ));
                }
                let slot = *next_slot;
                *next_slot = next_slot
                    .checked_add(1)
                    .ok_or_else(|| error(&expr.span, "E_LIMIT", "local slot limit exceeded"))?;
                env.insert(name.as_str(), (slot, ty, mutable));
                if propagate {
                    (End::TryBind(slot, annotation.clone()), true)
                } else {
                    (End::Bind(slot, annotation.clone()), true)
                }
            }
            Stmt::Assign(name, expr, statement_span) => {
                let (slot, declared, mutable) =
                    env.get(name.as_str()).cloned().ok_or_else(|| {
                        error(
                            statement_span,
                            "E_NAME",
                            format!("undefined identifier {name}"),
                        )
                    })?;
                if !mutable {
                    return Err(error(
                        statement_span,
                        "E_IMMUTABLE",
                        format!("cannot assign to immutable binding {name}"),
                    ));
                }
                let ty = infer(expr, &env, signatures, requests, moved, &mut ops, 0)?;
                require_type(&ty, &declared, &expr.span)?;
                push_narrow_cast(&mut ops, &declared, expr.span);
                (End::AssignTo(slot), true)
            }
            Stmt::Each(seq, handler) => {
                if expr_contains_move(seq) {
                    return Err(error(
                        &seq.span,
                        "E_MOVE",
                        "move is not supported inside a loop",
                    ));
                }
                let input = infer(seq, &env, signatures, requests, moved, &mut ops, 0)?;
                let &(id, callee) = signatures
                    .get(handler.as_str())
                    .ok_or_else(|| error(&seq.span, "E_NAME", "unknown iteration handler"))?;
                if !matches!(input, Type::Array(_) | Type::VectorI64)
                    || callee.params.len() != 1
                    || callee.params[0].1 != Type::I64
                    || callee.result != Type::Unit
                {
                    return Err(error(&seq.span, "E_TYPE", "invalid iteration types"));
                }
                (End::Each(id), true)
            }
            Stmt::If {
                condition,
                then_body,
                else_body,
                span: if_span,
            } => {
                if expr_contains_move(condition)
                    || block_contains_move(then_body)
                    || else_body.as_deref().is_some_and(block_contains_move)
                {
                    return Err(error(
                        if_span,
                        "E_MOVE",
                        "move is not supported inside a branch or loop",
                    ));
                }
                let condition_type =
                    infer(condition, &env, signatures, requests, moved, &mut ops, 0)?;
                require_type(&condition_type, &Type::Bool, &condition.span)?;
                let mut then_moved = moved.clone();
                let (then_block, then_falls) = lower_block(
                    then_body,
                    result.clone(),
                    signatures,
                    requests,
                    &env,
                    next_slot,
                    &mut then_moved,
                    loop_depth,
                    *if_span,
                )?;
                let (else_block, else_falls) = if let Some(body) = else_body {
                    let mut else_moved = moved.clone();
                    let (block, falls) = lower_block(
                        body,
                        result.clone(),
                        signatures,
                        requests,
                        &env,
                        next_slot,
                        &mut else_moved,
                        loop_depth,
                        *if_span,
                    )?;
                    (Some(Box::new(block)), falls)
                } else {
                    (None, true)
                };
                (
                    End::If {
                        then_block: Box::new(then_block),
                        else_block,
                    },
                    then_falls || else_falls,
                )
            }
            Stmt::For {
                binder,
                sequence,
                body,
                span: for_span,
            } => {
                if expr_contains_move(sequence) || block_contains_move(body) {
                    return Err(error(
                        for_span,
                        "E_MOVE",
                        "move is not supported inside a branch or loop",
                    ));
                }
                let input = infer(sequence, &env, signatures, requests, moved, &mut ops, 0)?;
                if !matches!(input, Type::Array(_) | Type::VectorI64) {
                    return Err(error(
                        &sequence.span,
                        "E_TYPE",
                        "for requires an integer sequence",
                    ));
                }
                let slot = *next_slot;
                *next_slot = next_slot
                    .checked_add(1)
                    .ok_or_else(|| error(for_span, "E_LIMIT", "local slot limit exceeded"))?;
                let mut loop_env = env.clone();
                loop_env.insert(binder.as_str(), (slot, Type::I64, false));
                let mut loop_moved = moved.clone();
                let (block, _) = lower_block(
                    body,
                    result.clone(),
                    signatures,
                    requests,
                    &loop_env,
                    next_slot,
                    &mut loop_moved,
                    loop_depth + 1,
                    *for_span,
                )?;
                (
                    End::For {
                        binder: slot,
                        block: Box::new(block),
                    },
                    true,
                )
            }
            Stmt::While {
                condition,
                body,
                span: while_span,
            } => {
                let mut loop_moved = moved.clone();
                if expr_contains_move(condition) || block_contains_move(body) {
                    return Err(error(
                        while_span,
                        "E_MOVE",
                        "move is not supported inside a branch or loop",
                    ));
                }
                let condition_type = infer(
                    condition,
                    &env,
                    signatures,
                    requests,
                    &mut loop_moved,
                    &mut ops,
                    0,
                )?;
                require_type(&condition_type, &Type::Bool, &condition.span)?;
                let (block, _) = lower_block(
                    body,
                    result.clone(),
                    signatures,
                    requests,
                    &env,
                    next_slot,
                    &mut loop_moved,
                    loop_depth + 1,
                    *while_span,
                )?;
                (
                    End::While {
                        block: Box::new(block),
                    },
                    true,
                )
            }
            Stmt::Break(statement_span) => {
                if loop_depth == 0 {
                    return Err(error(statement_span, "E_CONTROL", "break outside a loop"));
                }
                (End::Break, false)
            }
            Stmt::Continue(statement_span) => {
                if loop_depth == 0 {
                    return Err(error(
                        statement_span,
                        "E_CONTROL",
                        "continue outside a loop",
                    ));
                }
                (End::Continue, false)
            }
            Stmt::Return(expr) => {
                let mut preamble = Vec::new();
                let ty = if let Some(expr) = expr {
                    match &expr.kind {
                        ExprKind::MatchValue(scrut, arms) => {
                            let (op, ty) = super::match_lower::lower_match_value(
                                scrut,
                                arms,
                                expr.span,
                                &env,
                                signatures,
                                requests,
                                moved,
                                next_slot,
                                &mut preamble,
                                0,
                            )?;
                            ops.push(Node {
                                op,
                                ty: ty.clone(),
                                span: expr.span,
                            });
                            ty
                        }
                        ExprKind::MatchBits(scrut, arms) => {
                            let (op, ty) = super::match_lower::lower_match_bits(
                                scrut,
                                arms,
                                expr.span,
                                &env,
                                signatures,
                                requests,
                                moved,
                                next_slot,
                                &mut preamble,
                                0,
                            )?;
                            ops.push(Node {
                                op,
                                ty: ty.clone(),
                                span: expr.span,
                            });
                            ty
                        }
                        _ => infer(expr, &env, signatures, requests, moved, &mut ops, 0)?,
                    }
                } else {
                    Type::Unit
                };
                statements.extend(preamble);
                let origin = expr.as_ref().map_or(&span, |e| &e.span);
                require_type(&ty, &result, origin)?;
                if expr.is_some() {
                    push_narrow_cast(&mut ops, &result, *origin);
                }
                (End::Return(expr.is_some()), false)
            }
            Stmt::Print(expr) | Stmt::Expr(expr) => {
                let mut preamble = Vec::new();
                match &expr.kind {
                    ExprKind::MatchValue(scrut, arms) => {
                        let (op, ty) = super::match_lower::lower_match_value(
                            scrut,
                            arms,
                            expr.span,
                            &env,
                            signatures,
                            requests,
                            moved,
                            next_slot,
                            &mut preamble,
                            0,
                        )?;
                        ops.push(Node {
                            op,
                            ty,
                            span: expr.span,
                        });
                    }
                    ExprKind::MatchBits(scrut, arms) => {
                        let (op, ty) = super::match_lower::lower_match_bits(
                            scrut,
                            arms,
                            expr.span,
                            &env,
                            signatures,
                            requests,
                            moved,
                            next_slot,
                            &mut preamble,
                            0,
                        )?;
                        ops.push(Node {
                            op,
                            ty,
                            span: expr.span,
                        });
                    }
                    _ => {
                        infer(expr, &env, signatures, requests, moved, &mut ops, 0)?;
                    }
                }
                statements.extend(preamble);
                (
                    if matches!(statement, Stmt::Print(_)) {
                        End::Print
                    } else {
                        End::Discard
                    },
                    true,
                )
            }
            Stmt::Spawn {
                body,
                span: spawn_span,
            } => {
                if block_contains_escaping_control(body, 0) {
                    return Err(error(
                        spawn_span,
                        "E_CONTROL",
                        "return/break/continue cannot escape spawn block",
                    ));
                }
                let mut child_moved = moved.clone();
                let (child_block, _) = lower_block(
                    body,
                    result.clone(),
                    signatures,
                    requests,
                    &env,
                    next_slot,
                    &mut child_moved,
                    0,
                    *spawn_span,
                )?;
                moved.extend(child_moved);
                ops.push(Node {
                    op: Op::Bool(true),
                    ty: Type::Bool,
                    span: *spawn_span,
                });
                (
                    End::If {
                        then_block: Box::new(child_block),
                        else_block: None,
                    },
                    true,
                )
            }
        };
        statements.push(Statement { ops, end });
        can_fall_through = falls;
    }
    Ok((Block { statements, span }, can_fall_through))
}

fn block_contains_escaping_control(stmts: &[Stmt], loop_depth: usize) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Return(_) => true,
        Stmt::Break(_) | Stmt::Continue(_) => loop_depth == 0,
        Stmt::If {
            then_body,
            else_body,
            ..
        } => {
            block_contains_escaping_control(then_body, loop_depth)
                || else_body
                    .as_deref()
                    .is_some_and(|b| block_contains_escaping_control(b, loop_depth))
        }
        Stmt::For { body, .. } | Stmt::While { body, .. } => {
            block_contains_escaping_control(body, loop_depth + 1)
        }
        Stmt::Spawn { body, .. } => block_contains_escaping_control(body, 0),
        _ => false,
    })
}

pub(super) fn validate_type(ty: &Type, span: &Span) -> Result<(), Error> {
    if matches!(ty, Type::Named(..)) {
        return Err(error(span, "E_TYPE", "unresolved nominal type"));
    }
    if matches!(ty,Type::Array(n) if *n>crate::frontend::COLLECTION_LIMIT) {
        return Err(error(span, "E_LIMIT", "invalid array length"));
    }
    if let Type::Simd(n) = ty {
        if !matches!(n, 2 | 4 | 8 | 16) {
            return Err(error(
                span,
                "E_SHAPE",
                "SIMD lane count must be 2, 4, 8, or 16",
            ));
        }
    }
    if let Type::Tensor(r, c) | Type::TensorBF16(r, c) | Type::TensorFP16(r, c) = ty {
        area(*r, *c, span)?;
    }
    Ok(())
}
pub(super) fn require_type(actual: &Type, expected: &Type, span: &Span) -> Result<(), Error> {
    if actual == expected {
        Ok(())
    } else {
        Err(error(
            span,
            "E_TYPE",
            format!("expected {expected:?}, found {actual:?}"),
        ))
    }
}
pub(crate) fn is_numeric_type(t: &Type) -> bool {
    matches!(
        t,
        Type::I8
            | Type::I16
            | Type::I32
            | Type::I64
            | Type::U8
            | Type::U16
            | Type::U32
            | Type::U64
            | Type::F16
            | Type::F32
            | Type::F64
            | Type::BF16
            | Type::F8E4M3
            | Type::I4
            | Type::Trit
    )
}
fn validate_literal_range(expr: &Expr, expected: &Type, span: &Span) -> Result<(), Error> {
    // Extract literal value (possibly negated)
    let (neg, lit_kind) = match &expr.kind {
        ExprKind::Neg(inner) => (
            true,
            match &inner.kind {
                ExprKind::Int(v) => Some(LitVal::Int(*v)),
                ExprKind::Float(_v) => Some(LitVal::Float),
                _ => None,
            },
        ),
        ExprKind::Int(v) => (false, Some(LitVal::Int(*v))),
        ExprKind::Float(_v) => (false, Some(LitVal::Float)),
        _ => (false, None),
    };
    let Some(lit) = lit_kind else { return Ok(()) };
    match (lit, expected) {
        (LitVal::Int(v), Type::U8) => {
            let val = if neg {
                match v.checked_neg() {
                    Some(x) => x,
                    None => {
                        return Err(error(
                            span,
                            "E_CAST_RANGE",
                            format!("literal {v} out of range"),
                        ))
                    }
                }
            } else {
                v
            };
            if !(0..=255).contains(&val) {
                return Err(error(
                    span,
                    "E_CAST_RANGE",
                    format!("literal {val} out of range for u8"),
                ));
            }
        }
        (LitVal::Int(v), Type::U16) => {
            let val = if neg {
                match v.checked_neg() {
                    Some(x) => x,
                    None => {
                        return Err(error(
                            span,
                            "E_CAST_RANGE",
                            format!("literal {v} out of range"),
                        ))
                    }
                }
            } else {
                v
            };
            if !(0..=65535).contains(&val) {
                return Err(error(
                    span,
                    "E_CAST_RANGE",
                    format!("literal {val} out of range for u16"),
                ));
            }
        }
        (LitVal::Int(v), Type::U32) => {
            let val = if neg {
                match v.checked_neg() {
                    Some(x) => x,
                    None => {
                        return Err(error(
                            span,
                            "E_CAST_RANGE",
                            format!("literal {v} out of range"),
                        ))
                    }
                }
            } else {
                v
            };
            if val < 0 || val > u32::MAX as i64 {
                return Err(error(
                    span,
                    "E_CAST_RANGE",
                    format!("literal {val} out of range for u32"),
                ));
            }
        }
        (LitVal::Int(v), Type::U64) => {
            let val = if neg {
                match v.checked_neg() {
                    Some(x) => x,
                    None => {
                        return Err(error(
                            span,
                            "E_CAST_RANGE",
                            format!("literal {v} out of range"),
                        ))
                    }
                }
            } else {
                v
            };
            if val < 0 {
                return Err(error(
                    span,
                    "E_CAST_RANGE",
                    format!("literal {val} out of range for u64"),
                ));
            }
        }
        (LitVal::Int(v), Type::I8) => {
            let val = if neg {
                match v.checked_neg() {
                    Some(x) => x,
                    None => {
                        return Err(error(
                            span,
                            "E_CAST_RANGE",
                            format!("literal {v} out of range"),
                        ))
                    }
                }
            } else {
                v
            };
            if !(-128..=127).contains(&val) {
                return Err(error(
                    span,
                    "E_CAST_RANGE",
                    format!("literal {val} out of range for i8"),
                ));
            }
        }
        (LitVal::Int(v), Type::I16) => {
            let val = if neg {
                match v.checked_neg() {
                    Some(x) => x,
                    None => {
                        return Err(error(
                            span,
                            "E_CAST_RANGE",
                            format!("literal {v} out of range"),
                        ))
                    }
                }
            } else {
                v
            };
            if !(-32768..=32767).contains(&val) {
                return Err(error(
                    span,
                    "E_CAST_RANGE",
                    format!("literal {val} out of range for i16"),
                ));
            }
        }
        (LitVal::Int(v), Type::I32) => {
            let val = if neg {
                match v.checked_neg() {
                    Some(x) => x,
                    None => {
                        return Err(error(
                            span,
                            "E_CAST_RANGE",
                            format!("literal {v} out of range"),
                        ))
                    }
                }
            } else {
                v
            };
            if !(i32::MIN as i64..=i32::MAX as i64).contains(&val) {
                return Err(error(
                    span,
                    "E_CAST_RANGE",
                    format!("literal {val} out of range for i32"),
                ));
            }
        }
        (LitVal::Int(v), Type::I4) => {
            let val = if neg {
                v.checked_neg().ok_or_else(|| {
                    error(span, "E_CAST_RANGE", format!("literal {v} out of range"))
                })?
            } else {
                v
            };
            if !(-8..=7).contains(&val) {
                return Err(error(
                    span,
                    "E_CAST_RANGE",
                    format!("literal {val} out of range for i4 (-8..=7)"),
                ));
            }
        }
        (LitVal::Int(v), Type::Trit) => {
            let val = if neg {
                v.checked_neg().ok_or_else(|| {
                    error(span, "E_CAST_RANGE", format!("literal {v} out of range"))
                })?
            } else {
                v
            };
            if !(-1..=1).contains(&val) {
                return Err(error(
                    span,
                    "E_CAST_RANGE",
                    format!("literal {val} out of range for trit (-1..=1)"),
                ));
            }
        }
        _ => {}
    }
    Ok(())
}
enum LitVal {
    Int(i64),
    Float,
}
fn needs_narrow_check(t: &Type) -> bool {
    matches!(t, Type::I8 | Type::I16 | Type::I32 | Type::I4 | Type::Trit)
}
fn push_narrow_cast(ops: &mut Vec<Node>, target: &Type, span: Span) {
    if needs_narrow_check(target) {
        ops.push(Node {
            op: Op::Cast(target.clone()),
            ty: target.clone(),
            span,
        });
    }
}
fn literal_coercible(lit: &Type, expected: &Type) -> bool {
    // Int literal -> any integer type; Float literal -> any float type (range checked at eval)
    (matches!(lit, Type::I64)
        && matches!(
            expected,
            Type::I8
                | Type::I16
                | Type::I32
                | Type::I64
                | Type::I4
                | Type::Trit
                | Type::U8
                | Type::U16
                | Type::U32
                | Type::U64
        ))
        || (matches!(lit, Type::F64)
            && matches!(
                expected,
                Type::F16 | Type::F32 | Type::F64 | Type::BF16 | Type::F8E4M3
            ))
        || (*lit == Type::I64
            && matches!(expected, Type::F32 | Type::F16 | Type::BF16 | Type::F8E4M3))
}
pub(crate) fn binary_type(op: char, a: &Type, b: &Type, span: &Span) -> Result<Type, Error> {
    if op == '@' {
        return match (a, b) {
            (Type::Tensor(m, k), Type::Tensor(j, n)) => {
                tensor::product_area((*m, *k), (*j, *n), span)?;
                Ok(Type::Tensor(*m, *n))
            }
            (Type::TensorBF16(m, k), Type::TensorBF16(j, n)) => {
                tensor::product_area((*m, *k), (*j, *n), span)?;
                Ok(Type::TensorBF16(*m, *n))
            }
            (Type::TensorFP16(m, k), Type::TensorFP16(j, n)) => {
                tensor::product_area((*m, *k), (*j, *n), span)?;
                Ok(Type::TensorFP16(*m, *n))
            }
            // N02: runtime-shaped operands; rank/inner dims checked at
            // runtime (E_SHAPE in values::binary_on).
            (Type::TensorDyn, Type::TensorDyn) => Ok(Type::TensorDyn),
            _ => Err(error(span, "E_TYPE", "@ requires two rank-2 tensors")),
        };
    }
    if op == '&' || op == '|' {
        if *a == Type::Bool && *b == Type::Bool {
            return Ok(Type::Bool);
        }
        return Err(error(
            span,
            "E_TYPE",
            "boolean operators require bool operands",
        ));
    }
    if op == '=' || op == 'n' {
        require_type(b, a, span)?;
        if matches!(
            a,
            Type::I8
                | Type::I16
                | Type::I32
                | Type::I64
                | Type::U8
                | Type::U16
                | Type::U32
                | Type::U64
                | Type::F16
                | Type::F32
                | Type::F64
                | Type::BF16
                | Type::F8E4M3
                | Type::I4
                | Type::Trit
                | Type::Bool
                | Type::String
        ) {
            return Ok(Type::Bool);
        }
        return Err(error(
            span,
            "E_TYPE",
            "equality requires matching scalar operands",
        ));
    }
    if matches!(op, '<' | 'l' | '>' | 'g') {
        require_type(b, a, span)?;
        if matches!(
            a,
            Type::I8
                | Type::I16
                | Type::I32
                | Type::I64
                | Type::U8
                | Type::U16
                | Type::U32
                | Type::U64
                | Type::F16
                | Type::F32
                | Type::F64
                | Type::BF16
                | Type::F8E4M3
                | Type::I4
                | Type::Trit
        ) {
            return Ok(Type::Bool);
        }
        return Err(error(
            span,
            "E_TYPE",
            "ordering requires matching numeric operands",
        ));
    }
    if !matches!(op, '+' | '-' | '*' | '/') {
        return Err(error(span, "E_OPERATOR", "unsupported binary operator"));
    }
    require_type(b, a, span)?;
    if matches!(
        a,
        Type::I8
            | Type::I16
            | Type::I32
            | Type::I64
            | Type::U8
            | Type::U16
            | Type::U32
            | Type::U64
            | Type::F16
            | Type::F32
            | Type::F64
            | Type::BF16
            | Type::F8E4M3
            | Type::I4
            | Type::Trit
            | Type::Simd(_)
            | Type::Tensor(_, _)
            | Type::TensorBF16(_, _)
            | Type::TensorFP16(_, _)
            | Type::TensorDyn
    ) {
        Ok(a.clone())
    } else {
        Err(error(
            span,
            "E_TYPE",
            "arithmetic requires numeric operands",
        ))
    }
}

fn expr_contains_move(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Move(_) => true,
        ExprKind::Call(_, args) | ExprKind::Builtin(_, args) | ExprKind::Data(_, _, args) => {
            args.iter().any(expr_contains_move)
        }
        ExprKind::Binary(_, left, right) => expr_contains_move(left) || expr_contains_move(right),
        ExprKind::Cast(_, value) | ExprKind::Neg(value) | ExprKind::Not(value) => {
            expr_contains_move(value)
        }
        ExprKind::Match(value, _) => expr_contains_move(value),
        ExprKind::MatchValue(value, arms) => {
            expr_contains_move(value) || arms.iter().any(|a| expr_contains_move(&a.body))
        }
        ExprKind::MatchBits(value, arms) => {
            expr_contains_move(value) || arms.iter().any(|a| expr_contains_move(&a.body))
        }
        ExprKind::Tensor(rows) => rows.iter().flatten().any(expr_contains_move),
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::Var(_) => false,
    }
}

fn block_contains_move(block: &[Stmt]) -> bool {
    block.iter().any(|statement| match statement {
        Stmt::Each(sequence, _) => expr_contains_move(sequence),
        Stmt::Let(_, _, expr)
        | Stmt::TryLet(_, _, expr)
        | Stmt::MutLet(_, _, expr)
        | Stmt::PlacedLet { expr, .. } => expr_contains_move(expr),
        Stmt::Assign(_, expr, _) => expr_contains_move(expr),
        Stmt::If {
            condition,
            then_body,
            else_body,
            ..
        } => {
            expr_contains_move(condition)
                || block_contains_move(then_body)
                || else_body.as_deref().is_some_and(block_contains_move)
        }
        Stmt::For { sequence, body, .. } => {
            expr_contains_move(sequence) || block_contains_move(body)
        }
        Stmt::While {
            condition, body, ..
        } => expr_contains_move(condition) || block_contains_move(body),
        Stmt::Spawn { body, .. } => block_contains_move(body),
        Stmt::Return(Some(expr)) | Stmt::Print(expr) | Stmt::Expr(expr) => expr_contains_move(expr),
        Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(None) => false,
    })
}

pub(super) fn infer(
    expr: &Expr,
    env: &HashMap<&str, (usize, Type, bool)>,
    signatures: &Signatures<'_>,
    requests: &mut Requests,
    moved: &mut BTreeSet<usize>,
    ops: &mut Vec<Node>,
    depth: usize,
) -> Result<Type, Error> {
    if depth > MAX_DEPTH {
        return Err(error(&expr.span, "E_LIMIT", "expression depth exceeded"));
    }
    let mut nested = |e| infer(e, env, signatures, requests, moved, ops, depth + 1);
    let (op, ty) = match &expr.kind {
        ExprKind::Int(v) => (Op::Int(*v), Type::I64),
        ExprKind::Float(v) if v.is_finite() => (Op::Float(v.to_bits()), Type::F64),
        ExprKind::Float(_) => {
            return Err(error(&expr.span, "E_NUMBER", "float literal out of range"))
        }
        ExprKind::Bool(v) => (Op::Bool(*v), Type::Bool),
        ExprKind::Str(v) => (Op::Str(v.clone()), Type::String),
        ExprKind::Var(name) => {
            let (slot, ty, _) = env.get(name.as_str()).ok_or_else(|| {
                error(&expr.span, "E_NAME", format!("undefined identifier {name}"))
            })?;
            if moved.contains(slot) {
                return Err(error(
                    &expr.span,
                    "E_MOVE",
                    "a moved binding cannot be read or moved again",
                ));
            }
            (Op::Read(*slot), ty.clone())
        }
        ExprKind::Move(value) => {
            let ExprKind::Var(name) = &value.kind else {
                return Err(error(&expr.span, "E_MOVE", "move requires a local binding"));
            };
            let (slot, ty, _) = env.get(name.as_str()).ok_or_else(|| {
                error(
                    &value.span,
                    "E_NAME",
                    format!("undefined identifier {name}"),
                )
            })?;
            if moved.contains(slot) {
                return Err(error(
                    &expr.span,
                    "E_MOVE",
                    "a moved binding cannot be read or moved again",
                ));
            }
            if !matches!(
                ty,
                Type::String
                    | Type::Tensor(_, _)
                    | Type::TensorBF16(_, _)
                    | Type::TensorFP16(_, _)
                    | Type::TensorDyn
            ) {
                return Err(error(
                    &expr.span,
                    "E_MOVE",
                    "move supports only string and tensor values",
                ));
            }
            moved.insert(*slot);
            (Op::Take(*slot), ty.clone())
        }
        ExprKind::Cast(to, x) => {
            let ty = nested(x)?;
            if !is_numeric_type(to) || !is_numeric_type(&ty) {
                return Err(error(
                    &expr.span,
                    "E_CAST",
                    format!("cannot convert {ty:?} to {to:?}; numeric operands required"),
                ));
            }
            (Op::Cast(to.clone()), to.clone())
        }
        ExprKind::Neg(x) => {
            let ty = nested(x)?;
            if !matches!(
                ty,
                Type::I8
                    | Type::I16
                    | Type::I32
                    | Type::I64
                    | Type::F16
                    | Type::F32
                    | Type::F64
                    | Type::BF16
            ) {
                return Err(error(
                    &expr.span,
                    "E_TYPE",
                    "negation requires a signed numeric operand",
                ));
            }
            (Op::Neg, ty)
        }
        ExprKind::Not(x) => {
            let ty = nested(x)?;
            if ty != Type::Bool {
                return Err(error(
                    &expr.span,
                    "E_TYPE",
                    "logical not requires a bool operand",
                ));
            }
            (Op::Not, Type::Bool)
        }
        ExprKind::Binary(op, a, b) => {
            let a = nested(a)?;
            let b = nested(b)?;
            (Op::Binary(*op), binary_type(*op, &a, &b, &expr.span)?)
        }
        ExprKind::Call(name, args) if crate::frontend::AdMode::split(name).is_some() => {
            let types = args.iter().map(nested).collect::<Result<Vec<_>, _>>()?;
            let (id, result) = requests.resolve(name, &types, args, signatures, expr.span)?;
            (Op::Call(id), result)
        }
        ExprKind::Call(name, args) => {
            let &(id, f) = signatures
                .get(name.as_str())
                .ok_or_else(|| error(&expr.span, "E_NAME", format!("undefined function {name}")))?;
            if args.len() != f.params.len() {
                return Err(error(
                    &expr.span,
                    "E_ARGUMENTS",
                    format!(
                        "{} expects {} arguments, found {}",
                        name,
                        f.params.len(),
                        args.len()
                    ),
                ));
            }
            for (a, (_, expected)) in args.iter().zip(&f.params) {
                let arg_ty = infer(a, env, signatures, requests, moved, ops, depth + 1)?;
                if &arg_ty != expected && literal_coercible(&arg_ty, expected) {
                    if matches!(
                        &a.kind,
                        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Neg(_)
                    ) {
                        validate_literal_range(a, expected, &a.span)?;
                        ops.push(Node {
                            op: Op::Cast(expected.clone()),
                            ty: expected.clone(),
                            span: a.span,
                        });
                    } else {
                        return Err(error(
                            &a.span,
                            "E_TYPE",
                            format!(
                                "expected {expected:?}, found {arg_ty:?}; use an explicit cast"
                            ),
                        ));
                    }
                } else {
                    require_type(&arg_ty, expected, &a.span)?;
                    push_narrow_cast(ops, expected, a.span);
                }
            }
            (Op::Call(id), f.result.clone())
        }
        ExprKind::Match(x, arms) => {
            let Type::Data(layout) = nested(x)? else {
                return Err(error(&expr.span, "E_TYPE", "match requires an enum"));
            };
            let get = |n: &str| {
                signatures
                    .get(n)
                    .copied()
                    .ok_or_else(|| error(&expr.span, "E_NAME", "unknown match handler"))
            };
            if arms.len() != 2 {
                return Err(error(&expr.span, "E_EXHAUSTIVE", "missing arms"));
            }
            let (a, left) = get(&arms[0].1)?;
            let (b, right) = get(&arms[1].1)?;
            if !layout.sum
                || left.result != right.result
                || ![left, right]
                    .iter()
                    .all(|f| f.params.len() == 1 && f.params[0].1 == layout.scalar.ty())
            {
                return Err(error(
                    &expr.span,
                    "E_TYPE",
                    "invalid match handler signature",
                ));
            }
            (Op::Case(a, b), left.result.clone())
        }
        ExprKind::MatchValue(..) | ExprKind::MatchBits(..) => {
            return Err(error(
                &expr.span,
                "E_PARSE",
                "bind match/match_bits result to a let variable, return, or print statement",
            ));
        }
        ExprKind::Data(op, t, args) => {
            let types = args
                .iter()
                .map(&mut nested)
                .collect::<Result<Vec<_>, _>>()?;
            let arity = op.arity(*t);
            if types.len() != arity {
                return Err(error(
                    &expr.span,
                    "E_ARGUMENTS",
                    format!(
                        "nominal operation expects {arity} arguments, found {}",
                        types.len()
                    ),
                ));
            }
            (Op::Data(*op, *t, arity), op.result(*t, &types, expr.span)?)
        }
        ExprKind::Builtin(op, args) => {
            let types = args.iter().map(nested).collect::<Result<Vec<_>, _>>()?;
            (Op::Builtin(*op, args.len()), op.result(&types, expr.span)?)
        }
        ExprKind::Tensor(rows) => {
            let cols = rows.first().map_or(0, Vec::len);
            if cols == 0 {
                return Err(error(
                    &expr.span,
                    "E_SHAPE",
                    "tensor literals require nonempty rows",
                ));
            }
            area(rows.len(), cols, &expr.span)?;
            for row in rows {
                if row.len() != cols {
                    return Err(error(&expr.span, "E_SHAPE", "ragged tensor literal"));
                }
                for e in row {
                    require_type(&nested(e)?, &Type::F64, &e.span)?
                }
            }
            (Op::Tensor(rows.len(), cols), Type::Tensor(rows.len(), cols))
        }
    };
    ops.push(Node {
        op,
        ty: ty.clone(),
        span: expr.span,
    });
    Ok(ty)
}

#[cfg(test)]
mod hir_tests {
    use super::*;
    use crate::frontend::parse;

    #[test]
    fn external_ast_cannot_shadow_generated_derivatives() {
        let mut p = parse("fn f(x:f64)->f64{return x*x;} fn main(){print(grad(f)(2.0));}").unwrap();
        let mut forged = p[0].clone();
        forged.name = "$ad:grad:f".into();
        p.push(forged);
        assert_eq!(check(&p).unwrap_err().code, "E_AD");
    }
    #[test]
    fn verifier_rejects_invalid_hir() {
        let p=parse("fn main(){let x=[[2.0]];print(f(x));} fn f(a:Tensor<f64,[1,1]>)->Tensor<f64,[1,1]>{return a@a;}").unwrap();
        for fault in 0..11 {
            let (_, mut m, _) = lower(&p).unwrap();
            let expr = &mut m.functions[0].statements[1].ops;
            match fault {
                0 => expr[1].op = Op::Call(9),
                1 => expr[0].op = Op::Read(2),
                2 => expr.clear(),
                3 => expr[1].ty = Type::Bool,
                4 => expr[0].span.end = usize::MAX,
                5 => m.entry = 1,
                6 => m.functions[1].statements.clear(),
                7 => m.functions[0].statements.swap(0, 1),
                8 => m.functions[0].statements[0].ops[1].op = Op::Tensor(usize::MAX, 2),
                9 => m.functions[0].statements[0].end = End::Bind(0, Some(Type::I64)),
                _ => m.functions[1].statements.push(Statement {
                    ops: vec![],
                    end: End::Return(false),
                }),
            }
            assert_eq!(m.verify().unwrap_err().code, "E_HIR");
        }
    }
    #[test]
    fn original_spans_survive_nfc_and_lowering() {
        let source = "функц main(){let café=2;хэвлэх(бодит64(cafe\u{301}));}";
        let ast = parse(source).unwrap();
        let (_, module, _) = lower(&ast).unwrap();
        let ops = &module.functions[0].statements[1].ops;
        let original: Vec<_> = ops
            .iter()
            .map(|node| &source[node.span.start..node.span.end])
            .collect();
        assert_eq!(original, ["cafe\u{301}", "бодит64(cafe\u{301})"]);
        assert_eq!(module.dump(), "module entry f0\nfn f0 [] -> Unit\n  int 2 : I64\n  bind 0\n  Read(0) : I64\n  Cast(F64) : F64\n  Print\n");
    }
    #[test]
    #[ignore = "release timing probe"]
    fn phase11_stage_times() {
        use std::{hint::black_box, time::Instant};
        let p = parse(include_str!("../../../../benchmarks/data/frontend.mn")).unwrap();
        for _ in 0..60 {
            let t = Instant::now();
            let (_, m, _) = lower(black_box(&p)).unwrap();
            let lower_ns = t.elapsed().as_nanos();
            let t = Instant::now();
            black_box(&m).verify().unwrap();
            println!("STAGE {lower_ns} {}", t.elapsed().as_nanos());
        }
    }
}
