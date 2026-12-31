//! Safe-Rust unboxed Register-IR JIT compiler and executor for `Executable`.
//!
//! Lowers closed scalar numeric/boolean functions (`i64`, `f64`, `bool`, `unit`)
//! into a flat, unboxed `u64` register-transfer IR with direct PC dispatch,
//! eliminating `Value` enum tagging overhead on hot arithmetic/recursive loops.
//! Programs using heap objects, tensors, channels, spawns, or builtins fall back
//! cleanly to `Executable::execute_fast` while keeping 100% semantic equivalence.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JitMode {
    UnboxedRegister,
    VmFallback,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RegKind {
    I64,
    F64,
    Bool,
    Unit,
}

#[derive(Clone, Copy, Debug)]
enum RegOp {
    LoadImm {
        dst: usize,
        bits: u64,
    },
    Mov {
        dst: usize,
        src: usize,
    },
    NegI64 {
        dst: usize,
        src: usize,
        span: Span,
    },
    NegF64 {
        dst: usize,
        src: usize,
    },
    AddI64 {
        dst: usize,
        a: usize,
        b: usize,
        span: Span,
    },
    SubI64 {
        dst: usize,
        a: usize,
        b: usize,
        span: Span,
    },
    MulI64 {
        dst: usize,
        a: usize,
        b: usize,
        span: Span,
    },
    DivI64 {
        dst: usize,
        a: usize,
        b: usize,
        span: Span,
    },
    AddF64 {
        dst: usize,
        a: usize,
        b: usize,
    },
    SubF64 {
        dst: usize,
        a: usize,
        b: usize,
    },
    MulF64 {
        dst: usize,
        a: usize,
        b: usize,
    },
    DivF64 {
        dst: usize,
        a: usize,
        b: usize,
    },
    CmpI64 {
        dst: usize,
        a: usize,
        b: usize,
        kind: u8,
    },
    CmpF64 {
        dst: usize,
        a: usize,
        b: usize,
        kind: u8,
    },
    And {
        dst: usize,
        a: usize,
        b: usize,
    },
    Or {
        dst: usize,
        a: usize,
        b: usize,
    },
    Not {
        dst: usize,
        src: usize,
    },
    I2F {
        dst: usize,
        src: usize,
    },
    F2I {
        dst: usize,
        src: usize,
        span: Span,
    },
    B2I {
        dst: usize,
        src: usize,
    },
    Print {
        src: usize,
        kind: RegKind,
        span: Span,
    },
    Jump {
        pc: usize,
    },
    Branch {
        cond: usize,
        yes: usize,
        no: usize,
    },
    Call {
        dst: usize,
        func: usize,
        arg_start: usize,
        arg_count: usize,
        depth_inc: usize,
        span: Span,
    },
    Ret {
        src: usize,
    },
    RetUnit,
    Trap {
        span: Span,
    },
}

struct CompiledFn {
    params: usize,
    regs: usize,
    code: Vec<RegOp>,
    /// Temporary contiguous call-argument copy buffer offsets per function are
    /// avoided by copying directly into the callee's register window.
    _entry_tag: (),
}

struct JitImage {
    entry: usize,
    functions: Vec<CompiledFn>,
}

fn kind_of(ty: &Type) -> Option<RegKind> {
    match ty {
        Type::I64 => Some(RegKind::I64),
        Type::F64 => Some(RegKind::F64),
        Type::Bool => Some(RegKind::Bool),
        Type::Unit => Some(RegKind::Unit),
        _ => None,
    }
}

fn compile_image(m: &Module<Inst>) -> Option<JitImage> {
    let mut fn_sigs: Vec<(usize, Vec<RegKind>, RegKind)> = Vec::with_capacity(m.functions.len());
    for f in &m.functions {
        let mut params = Vec::with_capacity(f.params.len());
        for t in &f.params {
            params.push(kind_of(t)?);
        }
        let ret = kind_of(&f.result)?;
        fn_sigs.push((f.params.len(), params, ret));
    }

    let mut functions = Vec::with_capacity(m.functions.len());
    for (fid, f) in m.functions.iter().enumerate() {
        let (_, ref param_kinds, _) = fn_sigs[fid];
        let mut locals_kind: Vec<RegKind> = param_kinds.clone();
        let mut code: Vec<RegOp> = Vec::new();
        let mut block_starts: Vec<usize> = vec![0; f.blocks.len()];
        let mut max_regs = locals_kind.len();

        // Scan max local slot count across all blocks so temporaries never alias locals.
        let mut g_locals = f.params.len();
        for b2 in &f.blocks {
            let mut bc = f.params.len();
            for ins in b2 {
                match ins.op {
                    Op::Bind => {
                        bc += 1;
                        g_locals = g_locals.max(bc);
                    }
                    Op::BindAt(s) | Op::AssignAt(s) => {
                        g_locals = g_locals.max(s + 1);
                    }
                    _ => {}
                }
            }
        }
        locals_kind.resize(g_locals, RegKind::Unit);
        max_regs = max_regs.max(g_locals);

        // Two-pass block assembly: patch Jump/Branch PCs after lowering all blocks.
        let mut fixups: Vec<(usize, usize, Option<usize>)> = Vec::new();
        for (bi, blk) in f.blocks.iter().enumerate() {
            block_starts[bi] = code.len();
            let mut stack: Vec<(usize, RegKind)> = Vec::new();
            let mut reg_cursor = g_locals;
            let alloc =
                |k: RegKind, stk: &mut Vec<(usize, RegKind)>, cur: &mut usize, mx: &mut usize| {
                    let r = *cur;
                    *cur += 1;
                    if *cur > *mx {
                        *mx = *cur;
                    }
                    stk.push((r, k));
                    r
                };

            let mut bind_cursor = f.params.len();
            for ins in blk {
                let sp = ins.span;
                match ins.op {
                    Op::Statement | Op::Enter(_) => {}
                    Op::Drop => {
                        stack.pop()?;
                    }
                    Op::Const(k) | Op::EnterConst(_, k) => {
                        let (bits, rk) = match m.constants.get(k)? {
                            Literal::Int(x) => (*x as u64, RegKind::I64),
                            Literal::Float(b) => (*b, RegKind::F64),
                            Literal::Bool(b) => (u64::from(*b), RegKind::Bool),
                            Literal::Text(_) => return None,
                        };
                        let dst = alloc(rk, &mut stack, &mut reg_cursor, &mut max_regs);
                        code.push(RegOp::LoadImm { dst, bits });
                    }
                    Op::Local(slot) => {
                        let rk = *locals_kind.get(slot)?;
                        let dst = alloc(rk, &mut stack, &mut reg_cursor, &mut max_regs);
                        code.push(RegOp::Mov { dst, src: slot });
                    }
                    Op::Bind => {
                        let (src, rk) = stack.pop()?;
                        let slot = bind_cursor;
                        if slot >= g_locals {
                            return None;
                        }
                        bind_cursor += 1;
                        locals_kind[slot] = rk;
                        code.push(RegOp::Mov { dst: slot, src });
                    }
                    Op::BindAt(slot) | Op::AssignAt(slot) => {
                        let (src, rk) = stack.pop()?;
                        if slot >= g_locals {
                            return None;
                        }
                        locals_kind[slot] = rk;
                        code.push(RegOp::Mov { dst: slot, src });
                    }
                    Op::Neg => {
                        let (src, rk) = stack.pop()?;
                        let dst = alloc(rk, &mut stack, &mut reg_cursor, &mut max_regs);
                        match rk {
                            RegKind::I64 => code.push(RegOp::NegI64 { dst, src, span: sp }),
                            RegKind::F64 => code.push(RegOp::NegF64 { dst, src }),
                            _ => return None,
                        }
                    }
                    Op::Add | Op::Sub | Op::Mul | Op::Div => {
                        let (b, bk) = stack.pop()?;
                        let (a, ak) = stack.pop()?;
                        if ak != bk {
                            return None;
                        }
                        let dst = alloc(ak, &mut stack, &mut reg_cursor, &mut max_regs);
                        let rop = match (ak, ins.op) {
                            (RegKind::I64, Op::Add) => RegOp::AddI64 {
                                dst,
                                a,
                                b,
                                span: sp,
                            },
                            (RegKind::I64, Op::Sub) => RegOp::SubI64 {
                                dst,
                                a,
                                b,
                                span: sp,
                            },
                            (RegKind::I64, Op::Mul) => RegOp::MulI64 {
                                dst,
                                a,
                                b,
                                span: sp,
                            },
                            (RegKind::I64, Op::Div) => RegOp::DivI64 {
                                dst,
                                a,
                                b,
                                span: sp,
                            },
                            (RegKind::F64, Op::Add) => RegOp::AddF64 { dst, a, b },
                            (RegKind::F64, Op::Sub) => RegOp::SubF64 { dst, a, b },
                            (RegKind::F64, Op::Mul) => RegOp::MulF64 { dst, a, b },
                            (RegKind::F64, Op::Div) => RegOp::DivF64 { dst, a, b },
                            _ => return None,
                        };
                        code.push(rop);
                    }
                    Op::Eq | Op::Ne | Op::Lt | Op::Le | Op::Gt | Op::Ge => {
                        let (b, bk) = stack.pop()?;
                        let (a, ak) = stack.pop()?;
                        if ak != bk {
                            return None;
                        }
                        let kind = match ins.op {
                            Op::Eq => 0,
                            Op::Ne => 1,
                            Op::Lt => 2,
                            Op::Le => 3,
                            Op::Gt => 4,
                            _ => 5,
                        };
                        let dst = alloc(RegKind::Bool, &mut stack, &mut reg_cursor, &mut max_regs);
                        match ak {
                            RegKind::F64 => code.push(RegOp::CmpF64 { dst, a, b, kind }),
                            RegKind::I64 | RegKind::Bool | RegKind::Unit => {
                                code.push(RegOp::CmpI64 { dst, a, b, kind })
                            }
                        }
                    }
                    Op::And | Op::Or => {
                        let (b, _) = stack.pop()?;
                        let (a, _) = stack.pop()?;
                        let dst = alloc(RegKind::Bool, &mut stack, &mut reg_cursor, &mut max_regs);
                        code.push(if ins.op == Op::And {
                            RegOp::And { dst, a, b }
                        } else {
                            RegOp::Or { dst, a, b }
                        });
                    }
                    Op::Not => {
                        let (src, _) = stack.pop()?;
                        let dst = alloc(RegKind::Bool, &mut stack, &mut reg_cursor, &mut max_regs);
                        code.push(RegOp::Not { dst, src });
                    }
                    Op::I64 => {
                        let (src, rk) = stack.pop()?;
                        let dst = alloc(RegKind::I64, &mut stack, &mut reg_cursor, &mut max_regs);
                        match rk {
                            RegKind::F64 => code.push(RegOp::F2I { dst, src, span: sp }),
                            RegKind::Bool => code.push(RegOp::B2I { dst, src }),
                            RegKind::I64 => code.push(RegOp::Mov { dst, src }),
                            RegKind::Unit => return None,
                        }
                    }
                    Op::F64 => {
                        let (src, rk) = stack.pop()?;
                        let dst = alloc(RegKind::F64, &mut stack, &mut reg_cursor, &mut max_regs);
                        match rk {
                            RegKind::I64 => code.push(RegOp::I2F { dst, src }),
                            RegKind::F64 => code.push(RegOp::Mov { dst, src }),
                            _ => return None,
                        }
                    }
                    Op::Print => {
                        let (src, kind) = stack.pop()?;
                        code.push(RegOp::Print {
                            src,
                            kind,
                            span: sp,
                        });
                    }
                    Op::Jump(target) => {
                        let idx = code.len();
                        code.push(RegOp::Jump { pc: target });
                        fixups.push((idx, target, None));
                    }
                    Op::Branch(yes, no) => {
                        let (cond, _) = stack.pop()?;
                        let idx = code.len();
                        code.push(RegOp::Branch { cond, yes, no });
                        fixups.push((idx, yes, Some(no)));
                    }
                    Op::Call(callee, d) => {
                        let (argc, _, ret_kind) = fn_sigs.get(callee)?;
                        if stack.len() < *argc {
                            return None;
                        }
                        let start = stack.len() - argc;
                        let arg_regs: Vec<usize> = stack[start..].iter().map(|(r, _)| *r).collect();
                        stack.truncate(start);
                        // Pack args into contiguous temporary registers so callee init is one slice copy.
                        let arg_start = reg_cursor;
                        reg_cursor += argc;
                        if reg_cursor > max_regs {
                            max_regs = reg_cursor;
                        }
                        for (i, r) in arg_regs.into_iter().enumerate() {
                            code.push(RegOp::Mov {
                                dst: arg_start + i,
                                src: r,
                            });
                        }
                        let dst = alloc(*ret_kind, &mut stack, &mut reg_cursor, &mut max_regs);
                        code.push(RegOp::Call {
                            dst,
                            func: callee,
                            arg_start,
                            arg_count: *argc,
                            depth_inc: 2 + d,
                            span: sp,
                        });
                    }
                    Op::Return => {
                        let (src, _) = stack.pop()?;
                        code.push(RegOp::Ret { src });
                    }
                    Op::UnitReturn => {
                        code.push(RegOp::RetUnit);
                    }
                    Op::Unreachable => {
                        code.push(RegOp::Trap { span: sp });
                    }
                    _ => return None,
                }
            }
        }
        for (idx, yes, no_opt) in fixups {
            let ypc = *block_starts.get(yes)?;
            match &mut code[idx] {
                RegOp::Jump { pc } => *pc = ypc,
                RegOp::Branch { yes: y, no: n, .. } => {
                    *y = ypc;
                    *n = *block_starts.get(no_opt?)?;
                }
                _ => return None,
            }
        }
        functions.push(CompiledFn {
            params: f.params.len(),
            regs: max_regs.max(1),
            code,
            _entry_tag: (),
        });
    }

    Some(JitImage {
        entry: m.entry,
        functions,
    })
}

#[derive(Clone, Copy)]
struct JitFrame {
    fid: usize,
    pc: usize,
    reg_base: usize,
    dst_reg: usize,
    depth: usize,
}

impl Executable {
    /// Execute via the safe-Rust unboxed Register-IR JIT when the program is
    /// closed scalar numeric/control-flow, otherwise falling back seamlessly to
    /// [`Executable::execute_fast`].
    pub fn execute_jit(&self, limits: Limits) -> Result<(String, Statistics, JitMode), Trap> {
        let Some(img) = compile_image(&self.0) else {
            let (out, stats) = self.execute(limits)?;
            return Ok((out, stats, JitMode::VmFallback));
        };
        let entry = &img.functions[img.entry];
        let mut regs: Vec<u64> = vec![0; entry.regs];
        let mut frames: Vec<JitFrame> = Vec::with_capacity(64);
        frames.push(JitFrame {
            fid: img.entry,
            pc: 0,
            reg_base: 0,
            dst_reg: 0,
            depth: 0,
        });
        let mut output = String::new();
        let mut stats = Statistics {
            peak_frames: 1,
            ..Statistics::default()
        };
        let max_depth = MAX_DEPTH;
        let fail = |e: Error, frames: &[JitFrame]| Trap {
            error: e,
            frames: frames.iter().map(|f| (f.fid, 0, f.pc)).collect(),
        };

        let mut fi = 0usize;
        let mut cur_code = img.functions[img.entry].code.as_slice();
        let mut cur_base = 0usize;
        let mut cur_pc = 0usize;

        loop {
            if stats.instructions >= limits.instructions {
                return Err(fail(
                    error(
                        &Span::default(),
                        "E_LIMIT",
                        "JIT instruction budget exceeded",
                    ),
                    &frames,
                ));
            }
            stats.instructions += 1;
            let op = cur_code[cur_pc];
            cur_pc += 1;
            match op {
                RegOp::LoadImm { dst, bits } => regs[cur_base + dst] = bits,
                RegOp::Mov { dst, src } => regs[cur_base + dst] = regs[cur_base + src],
                RegOp::NegI64 { dst, src, span } => {
                    let x = regs[cur_base + src] as i64;
                    let r = x.checked_neg().ok_or_else(|| {
                        fail(
                            error(&span, "E_OVERFLOW", "integer negation overflow"),
                            &frames,
                        )
                    })?;
                    regs[cur_base + dst] = r as u64;
                }
                RegOp::NegF64 { dst, src } => {
                    let x = f64::from_bits(regs[cur_base + src]);
                    regs[cur_base + dst] = (-x).to_bits();
                }
                RegOp::AddI64 { dst, a, b, span } => {
                    let r = (regs[cur_base + a] as i64)
                        .checked_add(regs[cur_base + b] as i64)
                        .ok_or_else(|| {
                            fail(
                                error(&span, "E_OVERFLOW", "integer arithmetic overflow"),
                                &frames,
                            )
                        })?;
                    regs[cur_base + dst] = r as u64;
                }
                RegOp::SubI64 { dst, a, b, span } => {
                    let r = (regs[cur_base + a] as i64)
                        .checked_sub(regs[cur_base + b] as i64)
                        .ok_or_else(|| {
                            fail(
                                error(&span, "E_OVERFLOW", "integer arithmetic overflow"),
                                &frames,
                            )
                        })?;
                    regs[cur_base + dst] = r as u64;
                }
                RegOp::MulI64 { dst, a, b, span } => {
                    let r = (regs[cur_base + a] as i64)
                        .checked_mul(regs[cur_base + b] as i64)
                        .ok_or_else(|| {
                            fail(
                                error(&span, "E_OVERFLOW", "integer arithmetic overflow"),
                                &frames,
                            )
                        })?;
                    regs[cur_base + dst] = r as u64;
                }
                RegOp::DivI64 { dst, a, b, span } => {
                    let bv = regs[cur_base + b] as i64;
                    if bv == 0 {
                        return Err(fail(
                            error(&span, "E_DIV_ZERO", "division by zero"),
                            &frames,
                        ));
                    }
                    let r = (regs[cur_base + a] as i64).checked_div(bv).ok_or_else(|| {
                        fail(
                            error(&span, "E_OVERFLOW", "integer arithmetic overflow"),
                            &frames,
                        )
                    })?;
                    regs[cur_base + dst] = r as u64;
                }
                RegOp::AddF64 { dst, a, b } => {
                    let r = f64::from_bits(regs[cur_base + a]) + f64::from_bits(regs[cur_base + b]);
                    regs[cur_base + dst] = r.to_bits();
                }
                RegOp::SubF64 { dst, a, b } => {
                    let r = f64::from_bits(regs[cur_base + a]) - f64::from_bits(regs[cur_base + b]);
                    regs[cur_base + dst] = r.to_bits();
                }
                RegOp::MulF64 { dst, a, b } => {
                    let r = f64::from_bits(regs[cur_base + a]) * f64::from_bits(regs[cur_base + b]);
                    regs[cur_base + dst] = r.to_bits();
                }
                RegOp::DivF64 { dst, a, b } => {
                    let r = f64::from_bits(regs[cur_base + a]) / f64::from_bits(regs[cur_base + b]);
                    regs[cur_base + dst] = r.to_bits();
                }
                RegOp::CmpI64 { dst, a, b, kind } => {
                    let av = regs[cur_base + a] as i64;
                    let bv = regs[cur_base + b] as i64;
                    let res = match kind {
                        0 => av == bv,
                        1 => av != bv,
                        2 => av < bv,
                        3 => av <= bv,
                        4 => av > bv,
                        _ => av >= bv,
                    };
                    regs[cur_base + dst] = u64::from(res);
                }
                RegOp::CmpF64 { dst, a, b, kind } => {
                    let av = f64::from_bits(regs[cur_base + a]);
                    let bv = f64::from_bits(regs[cur_base + b]);
                    let res = match kind {
                        0 => av == bv,
                        1 => av != bv,
                        2 => av < bv,
                        3 => av <= bv,
                        4 => av > bv,
                        _ => av >= bv,
                    };
                    regs[cur_base + dst] = u64::from(res);
                }
                RegOp::And { dst, a, b } => {
                    regs[cur_base + dst] = regs[cur_base + a] & regs[cur_base + b];
                }
                RegOp::Or { dst, a, b } => {
                    regs[cur_base + dst] = regs[cur_base + a] | regs[cur_base + b];
                }
                RegOp::Not { dst, src } => {
                    regs[cur_base + dst] = u64::from(regs[cur_base + src] == 0);
                }
                RegOp::I2F { dst, src } => {
                    regs[cur_base + dst] = (regs[cur_base + src] as i64 as f64).to_bits();
                }
                RegOp::F2I { dst, src, span } => {
                    let x = f64::from_bits(regs[cur_base + src]);
                    if !x.is_finite() || x < i64::MIN as f64 || x >= -(i64::MIN as f64) {
                        return Err(fail(
                            error(&span, "E_OVERFLOW", "float-to-int overflow"),
                            &frames,
                        ));
                    }
                    regs[cur_base + dst] = (x as i64) as u64;
                }
                RegOp::B2I { dst, src } => {
                    regs[cur_base + dst] = u64::from(regs[cur_base + src] != 0);
                }
                RegOp::Print { src, kind, span } => {
                    let v = match kind {
                        RegKind::I64 => {
                            super::super::values::Value::Int(regs[cur_base + src] as i64)
                        }
                        RegKind::F64 => {
                            super::super::values::Value::Float(f64::from_bits(regs[cur_base + src]))
                        }
                        RegKind::Bool => {
                            super::super::values::Value::Bool(regs[cur_base + src] != 0)
                        }
                        RegKind::Unit => super::super::values::Value::Unit,
                    };
                    v.print_line(&mut output, &span)
                        .map_err(|e| fail(e, &frames))?;
                }
                RegOp::Jump { pc } => cur_pc = pc,
                RegOp::Branch { cond, yes, no } => {
                    cur_pc = if regs[cur_base + cond] != 0 { yes } else { no };
                }
                RegOp::Call {
                    dst,
                    func,
                    arg_start,
                    arg_count,
                    depth_inc,
                    span,
                } => {
                    let ndepth = frames[fi].depth + depth_inc;
                    if ndepth >= max_depth {
                        return Err(fail(
                            error(&span, "E_LIMIT", "call depth exceeded"),
                            &frames,
                        ));
                    }
                    frames[fi].pc = cur_pc;
                    frames[fi].dst_reg = dst;
                    let callee = &img.functions[func];
                    let new_base = regs.len();
                    regs.resize(new_base + callee.regs, 0);
                    let src_start = cur_base + arg_start;
                    for i in 0..arg_count.min(callee.params) {
                        regs[new_base + i] = regs[src_start + i];
                    }
                    frames.push(JitFrame {
                        fid: func,
                        pc: 0,
                        reg_base: new_base,
                        dst_reg: 0,
                        depth: ndepth,
                    });
                    fi += 1;
                    stats.peak_frames = stats.peak_frames.max(frames.len());
                    cur_code = callee.code.as_slice();
                    cur_base = new_base;
                    cur_pc = 0;
                }
                RegOp::Ret { src } => {
                    let ret_val = regs[cur_base + src];
                    let popped = frames.pop().unwrap();
                    regs.truncate(popped.reg_base);
                    if frames.is_empty() {
                        break;
                    }
                    fi -= 1;
                    cur_base = frames[fi].reg_base;
                    cur_pc = frames[fi].pc;
                    cur_code = img.functions[frames[fi].fid].code.as_slice();
                    regs[cur_base + frames[fi].dst_reg] = ret_val;
                }
                RegOp::RetUnit => {
                    let popped = frames.pop().unwrap();
                    regs.truncate(popped.reg_base);
                    if frames.is_empty() {
                        break;
                    }
                    fi -= 1;
                    cur_base = frames[fi].reg_base;
                    cur_pc = frames[fi].pc;
                    cur_code = img.functions[frames[fi].fid].code.as_slice();
                    regs[cur_base + frames[fi].dst_reg] = 0;
                }
                RegOp::Trap { span } => {
                    return Err(fail(error(&span, "E_CONTROL", "unreachable trap"), &frames));
                }
            }
        }
        Ok((output, stats, JitMode::UnboxedRegister))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::parse;

    #[test]
    fn differential_equivalence_interp_vm_and_unboxed_jit() {
        let cases = [
            ("fib", "fn fib(n: i64) -> i64 { if n <= 1 { return n; } return fib(n - 1) + fib(n - 2); }\nfn main() { print(fib(16)); }\n", "987\n"),
            ("float_loop", "fn main() { let mut i = 1; let mut s = 0.0; while i <= 10 { s = s + f64(i) * 0.5; i = i + 1; } print(s); }\n", "27.5\n"),
            ("bool_ops", "fn main() { let a = 5 > 3 && 2 <= 2; let b = !(4 == 5); print(a && b); print(10 - 3 * 2); }\n", "true\n4\n"),
        ];
        for (name, src, expected) in cases {
            let prog = parse(src).unwrap();
            let checked = crate::engine::validate(&prog).unwrap();
            let interp = checked.run().unwrap();
            let exe = checked.mir().unwrap().compile(true).unwrap();
            let (vm, _) = exe.execute(Limits::default()).unwrap();
            let (jit, _, mode) = exe.execute_jit(Limits::default()).unwrap();
            assert_eq!(
                mode,
                JitMode::UnboxedRegister,
                "case {name} should use unboxed JIT"
            );
            assert_eq!(interp, expected, "interp {name}");
            assert_eq!(vm, expected, "vm {name}");
            assert_eq!(jit, expected, "jit {name}");
        }

        // Negative parity: div-by-zero matches across interp, VM, and JIT.
        let bad = "fn main() { let x = 0; print(1 / x); }";
        let prog_bad = parse(bad).unwrap();
        let checked = crate::engine::validate(&prog_bad).unwrap();
        let exe = checked.mir().unwrap().compile(true).unwrap();
        assert_eq!(checked.run().unwrap_err().code, "E_DIV_ZERO");
        assert_eq!(
            exe.execute(Limits::default()).unwrap_err().error.code,
            "E_DIV_ZERO"
        );
        assert_eq!(
            exe.execute_jit(Limits::default()).unwrap_err().error.code,
            "E_DIV_ZERO"
        );

        // Fallback parity on matrix multiplication.
        let mm = "fn main() { let A = [[1.0, 2.0], [3.0, 4.0]]; let B = [[2.0, 0.0], [0.0, 2.0]]; print(A @ B); }";
        let prog_mm = parse(mm).unwrap();
        let checked_mm = crate::engine::validate(&prog_mm).unwrap();
        let exe_mm = checked_mm.mir().unwrap().compile(true).unwrap();
        let (jit_mm, _, mode_mm) = exe_mm.execute_jit(Limits::default()).unwrap();
        assert_eq!(mode_mm, JitMode::VmFallback);
        assert_eq!(jit_mm, checked_mm.run().unwrap());
    }
}
