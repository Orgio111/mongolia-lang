//! Rattle-style lightweight static contract verifier & bounds-check elimination pass.
use crate::domain::{flip_cmp, negate_cmp, Interval};
use mn_core::frontend::{Builtin, Expr, ExprKind, Function, Program, Span, Stmt, Type};
use std::collections::{BTreeSet, HashMap};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Violation {
    pub function: String,
    pub code: &'static str,
    pub detail: String,
    pub span: Span,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VerifyReport {
    pub functions_checked: usize,
    pub contracts_checked: usize,
    pub eliminated_bounds_checks: usize,
    pub eliminated_spans: Vec<Span>,
    pub violations: Vec<Violation>,
}

impl VerifyReport {
    pub fn is_ok(&self) -> bool {
        self.violations.is_empty()
    }
}

#[derive(Clone, Default)]
struct Env {
    intervals: HashMap<String, Interval>,
    non_zero: BTreeSet<String>,
    array_lens: HashMap<String, usize>,
}

struct Verifier<'a> {
    fns: HashMap<&'a str, &'a Function>,
    report: VerifyReport,
}

pub fn verify_program(program: &Program) -> VerifyReport {
    let mut fns = HashMap::new();
    for f in program {
        fns.insert(f.name.as_str(), f);
    }
    let mut v = Verifier {
        fns,
        report: VerifyReport::default(),
    };
    for f in program {
        v.check_function(f);
    }
    v.report
}

impl<'a> Verifier<'a> {
    fn check_function(&mut self, func: &Function) {
        self.report.functions_checked += 1;
        let has_contracts =
            !func.meta.contracts.requires.is_empty() || !func.meta.contracts.ensures.is_empty();
        self.report.contracts_checked +=
            func.meta.contracts.requires.len() + func.meta.contracts.ensures.len();

        let mut env = Env::default();
        for (name, ty) in &func.params {
            match ty {
                Type::I64 => {
                    env.intervals.insert(name.clone(), Interval::TOP_I64);
                }
                Type::I32 => {
                    env.intervals.insert(
                        name.clone(),
                        Interval {
                            lo: i32::MIN as i128,
                            hi: i32::MAX as i128,
                        },
                    );
                }
                Type::I16 => {
                    env.intervals.insert(
                        name.clone(),
                        Interval {
                            lo: i16::MIN as i128,
                            hi: i16::MAX as i128,
                        },
                    );
                }
                Type::I8 => {
                    env.intervals.insert(
                        name.clone(),
                        Interval {
                            lo: i8::MIN as i128,
                            hi: i8::MAX as i128,
                        },
                    );
                }
                Type::U8 => {
                    env.intervals
                        .insert(name.clone(), Interval { lo: 0, hi: 255 });
                }
                Type::U16 => {
                    env.intervals
                        .insert(name.clone(), Interval { lo: 0, hi: 65535 });
                }
                Type::Array(len) => {
                    env.array_lens.insert(name.clone(), *len);
                }
                _ => {}
            }
        }
        for req in &func.meta.contracts.requires {
            refine_env(&mut env, req);
        }
        self.check_block(&func.body, func, has_contracts, &mut env);
    }

    fn check_block(
        &mut self,
        stmts: &[Stmt],
        func: &Function,
        strict_overflow: bool,
        env: &mut Env,
    ) {
        for stmt in stmts {
            match stmt {
                Stmt::Let(name, ty, expr)
                | Stmt::MutLet(name, ty, expr)
                | Stmt::PlacedLet {
                    name, ty, expr, ..
                } => {
                    let iv = self.eval_expr(expr, func, strict_overflow, env);
                    if let Some(iv) = iv {
                        env.intervals.insert(name.clone(), iv);
                        if !iv.contains_zero() {
                            env.non_zero.insert(name.clone());
                        } else {
                            env.non_zero.remove(name);
                        }
                    }
                    if let Some(len) = infer_array_len(expr, ty.as_ref(), env) {
                        env.array_lens.insert(name.clone(), len);
                    }
                }
                Stmt::TryLet(name, _, expr) => {
                    let _ = self.eval_expr(expr, func, strict_overflow, env);
                    env.intervals.insert(name.clone(), Interval::TOP_I64);
                }
                Stmt::Assign(name, expr, _) => {
                    if let Some(iv) = self.eval_expr(expr, func, strict_overflow, env) {
                        env.intervals.insert(name.clone(), iv);
                        if !iv.contains_zero() {
                            env.non_zero.insert(name.clone());
                        } else {
                            env.non_zero.remove(name);
                        }
                    } else {
                        env.intervals.remove(name);
                        env.non_zero.remove(name);
                    }
                }
                Stmt::If {
                    condition,
                    then_body,
                    else_body,
                    ..
                } => {
                    let _ = self.eval_expr(condition, func, strict_overflow, env);
                    let mut then_env = env.clone();
                    refine_env(&mut then_env, condition);
                    self.check_block(then_body, func, strict_overflow, &mut then_env);

                    let mut else_env = env.clone();
                    refine_env_negated(&mut else_env, condition);
                    if let Some(eb) = else_body {
                        self.check_block(eb, func, strict_overflow, &mut else_env);
                    }
                    *env = join_env(&then_env, &else_env);
                }
                Stmt::For {
                    binder,
                    sequence,
                    body,
                    ..
                } => {
                    let mut loop_env = env.clone();
                    if let ExprKind::Builtin(Builtin::Range, args) = &sequence.kind {
                        if let Some(bound) = args
                            .first()
                            .and_then(|a| self.eval_expr(a, func, strict_overflow, env))
                        {
                            if bound.hi > 0 {
                                loop_env.intervals.insert(
                                    binder.clone(),
                                    Interval {
                                        lo: 0,
                                        hi: bound.hi - 1,
                                    },
                                );
                            }
                        }
                    } else if let Some(len) = infer_array_len(sequence, None, env) {
                        if len > 0 {
                            loop_env.intervals.insert(
                                binder.clone(),
                                Interval {
                                    lo: 0,
                                    hi: (len - 1) as i128,
                                },
                            );
                        }
                    }
                    let mut mutated = BTreeSet::new();
                    collect_mutated(body, &mut mutated);
                    for m in &mutated {
                        loop_env.intervals.insert(m.clone(), Interval::TOP_I64);
                        loop_env.non_zero.remove(m);
                    }
                    self.check_block(body, func, strict_overflow, &mut loop_env);
                    for m in mutated {
                        env.intervals.insert(m.clone(), Interval::TOP_I64);
                        env.non_zero.remove(&m);
                    }
                }
                Stmt::While {
                    condition, body, ..
                } => {
                    let mut mutated = BTreeSet::new();
                    collect_mutated(body, &mut mutated);
                    for m in &mutated {
                        env.intervals.insert(m.clone(), Interval::TOP_I64);
                        env.non_zero.remove(m);
                    }
                    let _ = self.eval_expr(condition, func, strict_overflow, env);
                    let mut body_env = env.clone();
                    refine_env(&mut body_env, condition);
                    self.check_block(body, func, strict_overflow, &mut body_env);
                }
                Stmt::Return(Some(expr)) => {
                    let ret_iv = self.eval_expr(expr, func, strict_overflow, env);
                    if !func.meta.contracts.ensures.is_empty() {
                        let mut post_env = env.clone();
                        if let Some(iv) = ret_iv {
                            post_env.intervals.insert("result".into(), iv);
                            post_env.intervals.insert("үрдүн".into(), iv);
                            if !iv.contains_zero() {
                                post_env.non_zero.insert("result".into());
                                post_env.non_zero.insert("үрдүн".into());
                            }
                        }
                        for ens in &func.meta.contracts.ensures {
                            if !prove_pred(&post_env, ens) {
                                self.report.violations.push(Violation {
                                    function: func.name.clone(),
                                    code: "E_CONTRACT_ENSURES",
                                    detail: format!(
                                        "postcondition not statically proven at return in '{}'",
                                        func.name
                                    ),
                                    span: expr.span,
                                });
                            }
                        }
                    }
                }
                Stmt::Print(expr) | Stmt::Expr(expr) | Stmt::Each(expr, _) => {
                    let _ = self.eval_expr(expr, func, strict_overflow, env);
                }
                Stmt::Spawn { body, .. } => {
                    let mut child_env = env.clone();
                    self.check_block(body, func, strict_overflow, &mut child_env);
                }
                Stmt::Return(None) | Stmt::Break(_) | Stmt::Continue(_) => {}
            }
        }
    }

    fn eval_expr(
        &mut self,
        expr: &Expr,
        func: &Function,
        strict_overflow: bool,
        env: &Env,
    ) -> Option<Interval> {
        match &expr.kind {
            ExprKind::Int(v) => Some(Interval::point(*v)),
            ExprKind::Var(name) => env.intervals.get(name).copied(),
            ExprKind::Neg(inner) => {
                let iv = self.eval_expr(inner, func, strict_overflow, env)?;
                let out = iv.iv_neg();
                if strict_overflow && !out.fits_i64() {
                    self.report.violations.push(Violation {
                        function: func.name.clone(),
                        code: "E_CONTRACT_OVERFLOW",
                        detail: format!("potential i64 negation overflow in '{}'", func.name),
                        span: expr.span,
                    });
                }
                Some(out)
            }
            ExprKind::Not(inner) => {
                let _ = self.eval_expr(inner, func, strict_overflow, env);
                None
            }
            ExprKind::Move(inner) | ExprKind::Cast(_, inner) => {
                self.eval_expr(inner, func, strict_overflow, env)
            }
            ExprKind::Binary(op, lhs, rhs) => {
                let l = self.eval_expr(lhs, func, strict_overflow, env);
                let r = self.eval_expr(rhs, func, strict_overflow, env);
                let (Some(li), Some(ri)) = (l, r) else {
                    return None;
                };
                match op {
                    '+' => {
                        let out = li.iv_add(ri);
                        if strict_overflow && !out.fits_i64() {
                            self.report.violations.push(Violation {
                                function: func.name.clone(),
                                code: "E_CONTRACT_OVERFLOW",
                                detail: format!(
                                    "potential i64 addition overflow [{}, {}] in '{}'",
                                    out.lo, out.hi, func.name
                                ),
                                span: expr.span,
                            });
                        }
                        Some(out)
                    }
                    '-' => {
                        let out = li.iv_sub(ri);
                        if strict_overflow && !out.fits_i64() {
                            self.report.violations.push(Violation {
                                function: func.name.clone(),
                                code: "E_CONTRACT_OVERFLOW",
                                detail: format!(
                                    "potential i64 subtraction overflow [{}, {}] in '{}'",
                                    out.lo, out.hi, func.name
                                ),
                                span: expr.span,
                            });
                        }
                        Some(out)
                    }
                    '*' => {
                        let out = li.iv_mul(ri);
                        if strict_overflow && !out.fits_i64() {
                            self.report.violations.push(Violation {
                                function: func.name.clone(),
                                code: "E_CONTRACT_OVERFLOW",
                                detail: format!(
                                    "potential i64 multiplication overflow [{}, {}] in '{}'",
                                    out.lo, out.hi, func.name
                                ),
                                span: expr.span,
                            });
                        }
                        Some(out)
                    }
                    '/' => {
                        let rhs_nonzero = !ri.contains_zero()
                            || matches!(&rhs.kind, ExprKind::Var(n) if env.non_zero.contains(n));
                        if !rhs_nonzero {
                            self.report.violations.push(Violation {
                                function: func.name.clone(),
                                code: "E_CONTRACT_DIV_ZERO",
                                detail: format!(
                                    "divisor may be zero (interval [{}, {}]) in '{}'",
                                    ri.lo, ri.hi, func.name
                                ),
                                span: expr.span,
                            });
                            return Some(Interval::TOP_I64);
                        }
                        Some(li.iv_div(ri))
                    }
                    _ => None,
                }
            }
            ExprKind::Call(callee_name, args) => {
                let mut arg_ivs = Vec::with_capacity(args.len());
                for a in args {
                    arg_ivs.push(self.eval_expr(a, func, strict_overflow, env));
                }
                if let Some(callee) = self.fns.get(callee_name.as_str()).copied() {
                    if !callee.meta.contracts.requires.is_empty() {
                        let mut call_env = Env::default();
                        for ((pname, _), iv) in callee.params.iter().zip(arg_ivs.iter()) {
                            if let Some(iv) = iv {
                                call_env.intervals.insert(pname.clone(), *iv);
                                if !iv.contains_zero() {
                                    call_env.non_zero.insert(pname.clone());
                                }
                            }
                        }
                        for req in &callee.meta.contracts.requires {
                            if !prove_pred(&call_env, req) {
                                self.report.violations.push(Violation {
                                    function: func.name.clone(),
                                    code: "E_CONTRACT_REQUIRES",
                                    detail: format!(
                                        "call to '{}' violates precondition in '{}'",
                                        callee.name, func.name
                                    ),
                                    span: expr.span,
                                });
                            }
                        }
                    }
                }
                None
            }
            ExprKind::Builtin(Builtin::Get, args) if args.len() == 2 => {
                let _ = self.eval_expr(&args[0], func, strict_overflow, env);
                let idx_iv = self.eval_expr(&args[1], func, strict_overflow, env);
                if let (Some(len), Some(idx)) = (infer_array_len(&args[0], None, env), idx_iv) {
                    if idx.lo >= 0 && idx.hi < len as i128 {
                        self.report.eliminated_bounds_checks += 1;
                        self.report.eliminated_spans.push(expr.span);
                    }
                }
                None
            }
            ExprKind::Builtin(Builtin::CheckedDiv, args) if args.len() == 2 => {
                let _ = self.eval_expr(&args[0], func, strict_overflow, env);
                let _ = self.eval_expr(&args[1], func, strict_overflow, env);
                None
            }
            ExprKind::Builtin(_, args) => {
                for a in args {
                    let _ = self.eval_expr(a, func, strict_overflow, env);
                }
                None
            }
            ExprKind::MatchValue(scrut, arms) => {
                let _ = self.eval_expr(scrut, func, strict_overflow, env);
                for arm in arms {
                    let _ = self.eval_expr(&arm.body, func, strict_overflow, env);
                }
                None
            }
            ExprKind::MatchBits(scrut, arms) => {
                let _ = self.eval_expr(scrut, func, strict_overflow, env);
                for arm in arms {
                    let _ = self.eval_expr(&arm.body, func, strict_overflow, env);
                }
                None
            }
            ExprKind::Tensor(rows) => {
                for row in rows {
                    for cell in row {
                        let _ = self.eval_expr(cell, func, strict_overflow, env);
                    }
                }
                None
            }
            ExprKind::Data(_, _, args) => {
                for a in args {
                    let _ = self.eval_expr(a, func, strict_overflow, env);
                }
                None
            }
            ExprKind::Match(scrut, _) => {
                let _ = self.eval_expr(scrut, func, strict_overflow, env);
                None
            }
            ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Str(_) => None,
        }
    }
}

fn infer_array_len(expr: &Expr, ann: Option<&Type>, env: &Env) -> Option<usize> {
    if let Some(Type::Array(n)) = ann {
        return Some(*n);
    }
    match &expr.kind {
        ExprKind::Builtin(Builtin::ArrayLiteral, items) => Some(items.len()),
        ExprKind::Var(name) => env.array_lens.get(name).copied(),
        _ => None,
    }
}

fn eval_simple(env: &Env, expr: &Expr) -> Option<Interval> {
    match &expr.kind {
        ExprKind::Int(v) => Some(Interval::point(*v)),
        ExprKind::Var(n) => env.intervals.get(n).copied(),
        ExprKind::Neg(x) => Some(eval_simple(env, x)?.iv_neg()),
        ExprKind::Binary('+', a, b) => Some(eval_simple(env, a)?.iv_add(eval_simple(env, b)?)),
        ExprKind::Binary('-', a, b) => Some(eval_simple(env, a)?.iv_sub(eval_simple(env, b)?)),
        ExprKind::Binary('*', a, b) => Some(eval_simple(env, a)?.iv_mul(eval_simple(env, b)?)),
        _ => None,
    }
}

fn refine_env(env: &mut Env, pred: &Expr) {
    match &pred.kind {
        ExprKind::Binary('&', l, r) => {
            refine_env(env, l);
            refine_env(env, r);
        }
        ExprKind::Binary(op @ ('=' | 'n' | '<' | 'l' | '>' | 'g'), l, r) => {
            if let ExprKind::Var(name) = &l.kind {
                if let Some(rhs_iv) = eval_simple(env, r) {
                    let cur = env
                        .intervals
                        .get(name)
                        .copied()
                        .unwrap_or(Interval::TOP_I64);
                    let refined = cur.refine(*op, rhs_iv);
                    env.intervals.insert(name.clone(), refined);
                    if (*op == 'n' && rhs_iv.lo == 0 && rhs_iv.hi == 0) || !refined.contains_zero()
                    {
                        env.non_zero.insert(name.clone());
                    }
                }
            }
            if let (ExprKind::Var(name), Some(fop)) = (&r.kind, flip_cmp(*op)) {
                if let Some(lhs_iv) = eval_simple(env, l) {
                    let cur = env
                        .intervals
                        .get(name)
                        .copied()
                        .unwrap_or(Interval::TOP_I64);
                    let refined = cur.refine(fop, lhs_iv);
                    env.intervals.insert(name.clone(), refined);
                    if (fop == 'n' && lhs_iv.lo == 0 && lhs_iv.hi == 0) || !refined.contains_zero()
                    {
                        env.non_zero.insert(name.clone());
                    }
                }
            }
        }
        _ => {}
    }
}

fn refine_env_negated(env: &mut Env, pred: &Expr) {
    if let ExprKind::Binary(op, l, r) = &pred.kind {
        if let Some(neg_op) = negate_cmp(*op) {
            let neg_expr = Expr {
                kind: ExprKind::Binary(neg_op, l.clone(), r.clone()),
                span: pred.span,
            };
            refine_env(env, &neg_expr);
        }
    }
}

fn prove_pred(env: &Env, pred: &Expr) -> bool {
    match &pred.kind {
        ExprKind::Bool(b) => *b,
        ExprKind::Binary('&', l, r) => prove_pred(env, l) && prove_pred(env, r),
        ExprKind::Binary('|', l, r) => prove_pred(env, l) || prove_pred(env, r),
        ExprKind::Binary(op @ ('=' | 'n' | '<' | 'l' | '>' | 'g'), l, r) => {
            if *op == 'n' {
                if let (ExprKind::Var(n), ExprKind::Int(0)) = (&l.kind, &r.kind) {
                    if env.non_zero.contains(n) {
                        return true;
                    }
                }
            }
            let (Some(li), Some(ri)) = (eval_simple(env, l), eval_simple(env, r)) else {
                return false;
            };
            Interval::definitely_holds(*op, li, ri)
        }
        _ => false,
    }
}

fn join_env(a: &Env, b: &Env) -> Env {
    let mut intervals = HashMap::new();
    for (k, va) in &a.intervals {
        if let Some(vb) = b.intervals.get(k) {
            intervals.insert(k.clone(), va.join(*vb));
        }
    }
    let non_zero = a.non_zero.intersection(&b.non_zero).cloned().collect();
    let mut array_lens = a.array_lens.clone();
    for (k, v) in &b.array_lens {
        array_lens.entry(k.clone()).or_insert(*v);
    }
    Env {
        intervals,
        non_zero,
        array_lens,
    }
}

fn collect_mutated(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    for stmt in stmts {
        match stmt {
            Stmt::Assign(name, _, _) => {
                out.insert(name.clone());
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_mutated(then_body, out);
                if let Some(eb) = else_body {
                    collect_mutated(eb, out);
                }
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } | Stmt::Spawn { body, .. } => {
                collect_mutated(body, out)
            }
            _ => {}
        }
    }
}
