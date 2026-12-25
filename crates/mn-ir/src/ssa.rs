#![forbid(unsafe_code)]
//! SSA IR with explicit Control-Flow Graph (CFG), Phi nodes, pure/effect tags,
//! and Cooper-Harvey-Kennedy iterative dominator tree computation.

use crate::hir::{HirExpr, HirFn, HirModule, HirStmt, HirType};
use std::collections::BTreeMap;
use std::fmt::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValId(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockId(pub usize);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Effect {
    Pure,
    Io,
    Memory,
    Call,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SsaOp {
    ConstInt(i64),
    ConstFloatBits(u64),
    ConstBool(bool),
    ConstStr(String),
    Copy(ValId),
    Neg(ValId),
    Not(ValId),
    Binary {
        op: char,
        lhs: ValId,
        rhs: ValId,
    },
    Call {
        callee: String,
        args: Vec<ValId>,
    },
    TensorNew {
        rows: usize,
        cols: usize,
        elems: Vec<ValId>,
    },
    Print(ValId),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Phi {
    pub dst: ValId,
    pub ty: HirType,
    pub incoming: Vec<(BlockId, ValId)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SsaInst {
    pub dst: Option<ValId>,
    pub ty: HirType,
    pub effect: Effect,
    pub op: SsaOp,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Terminator {
    Jump(BlockId),
    Branch {
        cond: ValId,
        then_bb: BlockId,
        else_bb: BlockId,
    },
    Return(Option<ValId>),
    Unreachable,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BasicBlock {
    pub id: BlockId,
    pub preds: Vec<BlockId>,
    pub phis: Vec<Phi>,
    pub insts: Vec<SsaInst>,
    pub term: Terminator,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SsaFn {
    pub name: String,
    pub params: Vec<(ValId, String, HirType)>,
    pub result: HirType,
    pub is_extern: bool,
    pub blocks: Vec<BasicBlock>,
    pub next_val: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SsaModule {
    pub functions: Vec<SsaFn>,
}

struct Builder {
    blocks: Vec<BasicBlock>,
    current: usize,
    next_val: usize,
    vars: BTreeMap<String, (ValId, HirType)>,
}

impl Builder {
    fn new_val(&mut self) -> ValId {
        let id = ValId(self.next_val);
        self.next_val += 1;
        id
    }

    fn new_block(&mut self) -> BlockId {
        let id = BlockId(self.blocks.len());
        self.blocks.push(BasicBlock {
            id,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Unreachable,
        });
        id
    }

    fn add_edge(&mut self, from: BlockId, to: BlockId) {
        if !self.blocks[to.0].preds.contains(&from) {
            self.blocks[to.0].preds.push(from);
        }
    }

    fn emit(&mut self, ty: HirType, effect: Effect, op: SsaOp) -> ValId {
        let dst = self.new_val();
        self.blocks[self.current].insts.push(SsaInst {
            dst: Some(dst),
            ty,
            effect,
            op,
        });
        dst
    }

    fn emit_void(&mut self, effect: Effect, op: SsaOp) {
        self.blocks[self.current].insts.push(SsaInst {
            dst: None,
            ty: HirType::Unit,
            effect,
            op,
        });
    }

    fn is_terminated(&self, bb: usize) -> bool {
        !matches!(self.blocks[bb].term, Terminator::Unreachable)
    }

    fn lower_expr(&mut self, expr: &HirExpr) -> (ValId, HirType) {
        match expr {
            HirExpr::Int(v) => (
                self.emit(HirType::I64, Effect::Pure, SsaOp::ConstInt(*v)),
                HirType::I64,
            ),
            HirExpr::FloatBits(b) => (
                self.emit(HirType::F64, Effect::Pure, SsaOp::ConstFloatBits(*b)),
                HirType::F64,
            ),
            HirExpr::Bool(b) => (
                self.emit(HirType::Bool, Effect::Pure, SsaOp::ConstBool(*b)),
                HirType::Bool,
            ),
            HirExpr::Str(s) => (
                self.emit(HirType::Str, Effect::Pure, SsaOp::ConstStr(s.clone())),
                HirType::Str,
            ),
            HirExpr::Var(n) => {
                if let Some((v, ty)) = self.vars.get(n) {
                    (*v, ty.clone())
                } else {
                    (
                        self.emit(HirType::I64, Effect::Memory, SsaOp::ConstInt(0)),
                        HirType::I64,
                    )
                }
            }
            HirExpr::Neg(x) => {
                let (v, t) = self.lower_expr(x);
                (self.emit(t.clone(), Effect::Pure, SsaOp::Neg(v)), t)
            }
            HirExpr::Not(x) => {
                let (v, _) = self.lower_expr(x);
                (
                    self.emit(HirType::Bool, Effect::Pure, SsaOp::Not(v)),
                    HirType::Bool,
                )
            }
            HirExpr::Binary(op, l, r) => {
                let (lv, lt) = self.lower_expr(l);
                let (rv, rt) = self.lower_expr(r);
                let ty = match op {
                    '<' | '>' | '=' | '!' | '&' | '|' => HirType::Bool,
                    '@' => match (&lt, &rt) {
                        (HirType::Tensor { rows, .. }, HirType::Tensor { cols, dtype, .. }) => {
                            HirType::Tensor {
                                rows: *rows,
                                cols: *cols,
                                dtype: dtype.clone(),
                            }
                        }
                        _ => HirType::TensorDyn,
                    },
                    _ => lt,
                };
                (
                    self.emit(
                        ty.clone(),
                        Effect::Pure,
                        SsaOp::Binary {
                            op: *op,
                            lhs: lv,
                            rhs: rv,
                        },
                    ),
                    ty,
                )
            }
            HirExpr::Call(callee, args) => {
                let vals = args.iter().map(|a| self.lower_expr(a).0).collect();
                (
                    self.emit(
                        HirType::I64,
                        Effect::Call,
                        SsaOp::Call {
                            callee: callee.clone(),
                            args: vals,
                        },
                    ),
                    HirType::I64,
                )
            }
            HirExpr::TensorLit(rows) => {
                let r = rows.len();
                let c = rows.first().map_or(0, Vec::len);
                let mut elems = Vec::with_capacity(r * c);
                for row in rows {
                    for e in row {
                        elems.push(self.lower_expr(e).0);
                    }
                }
                let ty = HirType::Tensor {
                    rows: r,
                    cols: c,
                    dtype: "f64".into(),
                };
                (
                    self.emit(
                        ty.clone(),
                        Effect::Pure,
                        SsaOp::TensorNew {
                            rows: r,
                            cols: c,
                            elems,
                        },
                    ),
                    ty,
                )
            }
        }
    }

    fn lower_stmts(&mut self, stmts: &[HirStmt]) {
        for s in stmts {
            if self.is_terminated(self.current) {
                break;
            }
            match s {
                HirStmt::Let { name, ty, expr, .. } => {
                    let (v, inf) = self.lower_expr(expr);
                    let final_ty = ty.clone().unwrap_or(inf);
                    self.vars.insert(name.clone(), (v, final_ty));
                }
                HirStmt::Assign { name, expr } => {
                    let (v, inf) = self.lower_expr(expr);
                    self.vars.insert(name.clone(), (v, inf));
                }
                HirStmt::Print(e) => {
                    let (v, _) = self.lower_expr(e);
                    self.emit_void(Effect::Io, SsaOp::Print(v));
                }
                HirStmt::Return(e) => {
                    let v = e.as_ref().map(|x| self.lower_expr(x).0);
                    self.blocks[self.current].term = Terminator::Return(v);
                }
                HirStmt::Expr(e) => {
                    let _ = self.lower_expr(e);
                }
                HirStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let (cv, _) = self.lower_expr(cond);
                    let entry_bb = BlockId(self.current);
                    let saved = self.vars.clone();
                    let then_bb = self.new_block();
                    let else_bb = self.new_block();
                    let merge_bb = self.new_block();
                    self.blocks[entry_bb.0].term = Terminator::Branch {
                        cond: cv,
                        then_bb,
                        else_bb,
                    };
                    self.add_edge(entry_bb, then_bb);
                    self.add_edge(entry_bb, else_bb);

                    self.current = then_bb.0;
                    self.lower_stmts(then_body);
                    let then_end = BlockId(self.current);
                    let then_vars = self.vars.clone();
                    let then_open = !self.is_terminated(then_end.0);
                    if then_open {
                        self.blocks[then_end.0].term = Terminator::Jump(merge_bb);
                        self.add_edge(then_end, merge_bb);
                    }

                    self.vars = saved.clone();
                    self.current = else_bb.0;
                    self.lower_stmts(else_body);
                    let else_end = BlockId(self.current);
                    let else_vars = self.vars.clone();
                    let else_open = !self.is_terminated(else_end.0);
                    if else_open {
                        self.blocks[else_end.0].term = Terminator::Jump(merge_bb);
                        self.add_edge(else_end, merge_bb);
                    }

                    self.current = merge_bb.0;
                    self.vars = saved;
                    if then_open && else_open {
                        let names: Vec<String> = self.vars.keys().cloned().collect();
                        for name in names {
                            let (tv, tt) = then_vars[&name].clone();
                            let (ev, _) = else_vars[&name].clone();
                            if tv != ev {
                                let dst = self.new_val();
                                self.blocks[merge_bb.0].phis.push(Phi {
                                    dst,
                                    ty: tt.clone(),
                                    incoming: vec![(then_end, tv), (else_end, ev)],
                                });
                                self.vars.insert(name, (dst, tt));
                            }
                        }
                    } else if then_open {
                        self.vars = then_vars;
                    } else if else_open {
                        self.vars = else_vars;
                    }
                }
                HirStmt::While { cond, body } => {
                    let pre_bb = BlockId(self.current);
                    let hdr_bb = self.new_block();
                    let body_bb = self.new_block();
                    let exit_bb = self.new_block();
                    self.blocks[pre_bb.0].term = Terminator::Jump(hdr_bb);
                    self.add_edge(pre_bb, hdr_bb);

                    self.current = hdr_bb.0;
                    let (cv, _) = self.lower_expr(cond);
                    self.blocks[hdr_bb.0].term = Terminator::Branch {
                        cond: cv,
                        then_bb: body_bb,
                        else_bb: exit_bb,
                    };
                    self.add_edge(hdr_bb, body_bb);
                    self.add_edge(hdr_bb, exit_bb);

                    let saved = self.vars.clone();
                    self.current = body_bb.0;
                    self.lower_stmts(body);
                    let body_end = BlockId(self.current);
                    if !self.is_terminated(body_end.0) {
                        self.blocks[body_end.0].term = Terminator::Jump(hdr_bb);
                        self.add_edge(body_end, hdr_bb);
                    }
                    self.vars = saved;
                    self.current = exit_bb.0;
                }
            }
        }
    }
}

fn lower_fn(f: &HirFn) -> SsaFn {
    let mut b = Builder {
        blocks: Vec::new(),
        current: 0,
        next_val: 0,
        vars: BTreeMap::new(),
    };
    let entry = b.new_block();
    b.current = entry.0;
    let mut params = Vec::new();
    for (name, ty) in &f.params {
        let vid = b.new_val();
        b.vars.insert(name.clone(), (vid, ty.clone()));
        params.push((vid, name.clone(), ty.clone()));
    }
    if !f.is_extern {
        b.lower_stmts(&f.body);
        if !b.is_terminated(b.current) {
            b.blocks[b.current].term = Terminator::Return(None);
        }
    } else {
        b.blocks[b.current].term = Terminator::Return(None);
    }
    SsaFn {
        name: f.name.clone(),
        params,
        result: f.result.clone(),
        is_extern: f.is_extern,
        blocks: b.blocks,
        next_val: b.next_val,
    }
}

pub fn lower_ssa(hir: &HirModule) -> SsaModule {
    SsaModule {
        functions: hir.functions.iter().map(lower_fn).collect(),
    }
}

/// Returns `idom[bb]` for each reachable block in `f` (entry maps to itself `0`).
/// Uses the iterative Cooper-Harvey-Kennedy dominator algorithm.
pub fn compute_dominators(f: &SsaFn) -> Vec<Option<usize>> {
    let n = f.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    // Reverse postorder via iterative DFS from entry block 0.
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut stack = vec![(0usize, false)];
    while let Some((bb, done)) = stack.pop() {
        if done {
            postorder.push(bb);
            continue;
        }
        if visited[bb] {
            continue;
        }
        visited[bb] = true;
        stack.push((bb, true));
        match f.blocks[bb].term {
            Terminator::Jump(t) => stack.push((t.0, false)),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                stack.push((else_bb.0, false));
                stack.push((then_bb.0, false));
            }
            _ => {}
        }
    }
    postorder.reverse(); // Now RPO
    let mut rpo_idx = vec![usize::MAX; n];
    for (pos, &bb) in postorder.iter().enumerate() {
        rpo_idx[bb] = pos;
    }
    let mut idom: Vec<Option<usize>> = vec![None; n];
    idom[0] = Some(0);

    let intersect =
        |mut b1: usize, mut b2: usize, idom: &[Option<usize>], rpo: &[usize]| -> usize {
            while b1 != b2 {
                while rpo[b1] > rpo[b2] {
                    b1 = idom[b1].unwrap_or(0);
                }
                while rpo[b2] > rpo[b1] {
                    b2 = idom[b2].unwrap_or(0);
                }
            }
            b1
        };

    let mut changed = true;
    while changed {
        changed = false;
        for &bb in &postorder {
            if bb == 0 {
                continue;
            }
            let processed: Vec<usize> = f.blocks[bb]
                .preds
                .iter()
                .map(|p| p.0)
                .filter(|&p| idom[p].is_some())
                .collect();
            let Some(&first) = processed.first() else {
                continue;
            };
            let mut new_idom = first;
            for &p in &processed[1..] {
                new_idom = intersect(p, new_idom, &idom, &rpo_idx);
            }
            if idom[bb] != Some(new_idom) {
                idom[bb] = Some(new_idom);
                changed = true;
            }
        }
    }
    idom
}

/// Emit deterministic textual SSA IR including dominator tree summary.
pub fn emit_ssa(module: &SsaModule) -> String {
    let mut out = String::from("mn.ssa v1\n");
    for f in &module.functions {
        let params = f
            .params
            .iter()
            .map(|(v, n, t)| format!("%{}:{} /*{n}*/", v.0, t.format_canon()))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(
            out,
            "func @{}({params}) -> {} {{",
            f.name,
            f.result.format_canon()
        );
        let idom = compute_dominators(f);
        for bb in &f.blocks {
            let preds = bb
                .preds
                .iter()
                .map(|p| format!("bb{}", p.0))
                .collect::<Vec<_>>()
                .join(",");
            let dom = idom
                .get(bb.id.0)
                .and_then(|d| *d)
                .map_or("unreach".into(), |d| format!("bb{d}"));
            let _ = writeln!(out, "  bb{}: ; preds=[{preds}] idom={dom}", bb.id.0);
            for phi in &bb.phis {
                let inc = phi
                    .incoming
                    .iter()
                    .map(|(p, v)| format!("[bb{}, %{}]", p.0, v.0))
                    .collect::<Vec<_>>()
                    .join(", ");
                let _ = writeln!(
                    out,
                    "    %{} = phi {} {inc}",
                    phi.dst.0,
                    phi.ty.format_canon()
                );
            }
            for inst in &bb.insts {
                let lhs = inst.dst.map_or(String::new(), |d| format!("%{} = ", d.0));
                let _ = writeln!(
                    out,
                    "    {lhs}{:?} : {} [{:?}]",
                    inst.op,
                    inst.ty.format_canon(),
                    inst.effect
                );
            }
            let _ = writeln!(out, "    {:?}", bb.term);
        }
        let _ = writeln!(out, "}}");
    }
    out
}
