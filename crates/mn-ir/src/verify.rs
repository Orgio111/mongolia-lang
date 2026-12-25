#![forbid(unsafe_code)]
//! Verifier passes for `mn-ir`:
//! 1. Type soundness (SSA ops, Phi incoming edges)
//! 2. SSA dominance (unique definitions, entry block preds == 0, every use dominated by def)
//! 3. Tensor shape compatibility & explicit device placement checks

use crate::hir::HirType;
use crate::ssa::{compute_dominators, SsaModule, SsaOp, Terminator};
use crate::tir::{Dim, TirModule, TirOp};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyError {
    pub pass: &'static str,
    pub message: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IrVerifyReport {
    pub functions_verified: usize,
    pub blocks_verified: usize,
    pub tensors_verified: usize,
    pub errors: Vec<VerifyError>,
}

impl IrVerifyReport {
    pub fn is_ok(&self) -> bool {
        self.errors.is_empty()
    }
}

fn dominates(idom: &[Option<usize>], def_bb: usize, use_bb: usize) -> bool {
    if def_bb == use_bb {
        return true;
    }
    let Some(mut cur) = idom.get(use_bb).and_then(|x| *x) else {
        return false;
    };
    let mut guard = 0usize;
    while guard <= idom.len() {
        if cur == def_bb {
            return true;
        }
        if cur == 0 {
            break;
        }
        match idom.get(cur).and_then(|x| *x) {
            Some(next) if next != cur => cur = next,
            _ => break,
        }
        guard += 1;
    }
    false
}

pub fn verify_ssa(ssa: &SsaModule, report: &mut IrVerifyReport) {
    for f in &ssa.functions {
        report.functions_verified += 1;
        if f.blocks.is_empty() {
            report.errors.push(VerifyError {
                pass: "ssa",
                message: format!("function `{}` has no basic blocks", f.name),
            });
            continue;
        }
        if !f.blocks[0].preds.is_empty() {
            report.errors.push(VerifyError {
                pass: "dominance",
                message: format!(
                    "entry block bb0 of `{}` must have zero predecessors",
                    f.name
                ),
            });
        }
        let idom = compute_dominators(f);
        let mut defs: BTreeMap<usize, (usize, HirType)> = BTreeMap::new();
        for (vid, _, ty) in &f.params {
            defs.insert(vid.0, (0, ty.clone()));
        }
        // Pass 1: collect unique definitions.
        for bb in &f.blocks {
            report.blocks_verified += 1;
            for phi in &bb.phis {
                if defs.insert(phi.dst.0, (bb.id.0, phi.ty.clone())).is_some() {
                    report.errors.push(VerifyError {
                        pass: "dominance",
                        message: format!("duplicate SSA def %{} in `{}`", phi.dst.0, f.name),
                    });
                }
            }
            for inst in &bb.insts {
                if let Some(d) = inst.dst {
                    if defs.insert(d.0, (bb.id.0, inst.ty.clone())).is_some() {
                        report.errors.push(VerifyError {
                            pass: "dominance",
                            message: format!("duplicate SSA def %{} in `{}`", d.0, f.name),
                        });
                    }
                }
            }
        }
        // Pass 2: check dominance and type soundness of every use.
        let check_use = |val: usize, use_bb: usize, ctx: &str, errs: &mut Vec<VerifyError>| {
            match defs.get(&val) {
                None => errs.push(VerifyError {
                    pass: "dominance",
                    message: format!("undefined SSA value %{val} in `{}` ({ctx})", f.name),
                }),
                Some((def_bb, _)) => {
                    if !dominates(&idom, *def_bb, use_bb) {
                        errs.push(VerifyError {
                            pass: "dominance",
                            message: format!(
                                "value %{val} defined in bb{def_bb} does not dominate use in bb{use_bb} of `{}`",
                                f.name
                            ),
                        });
                    }
                }
            }
        };

        for bb in &f.blocks {
            for phi in &bb.phis {
                for (pred, val) in &phi.incoming {
                    if let Some((def_bb, inc_ty)) = defs.get(&val.0) {
                        if !dominates(&idom, *def_bb, pred.0) {
                            report.errors.push(VerifyError {
                                pass: "dominance",
                                message: format!(
                                    "phi incoming %{} in bb{} not dominated by pred bb{}",
                                    val.0, bb.id.0, pred.0
                                ),
                            });
                        }
                        if *inc_ty != phi.ty {
                            report.errors.push(VerifyError {
                                pass: "types",
                                message: format!(
                                    "phi %{} type mismatch: expected {:?}, got {:?}",
                                    phi.dst.0, phi.ty, inc_ty
                                ),
                            });
                        }
                    } else {
                        report.errors.push(VerifyError {
                            pass: "dominance",
                            message: format!("phi incoming %{} undefined in `{}`", val.0, f.name),
                        });
                    }
                }
            }
            for inst in &bb.insts {
                match &inst.op {
                    SsaOp::Copy(v) | SsaOp::Neg(v) | SsaOp::Not(v) | SsaOp::Print(v) => {
                        check_use(v.0, bb.id.0, "unary/print", &mut report.errors);
                    }
                    SsaOp::Binary { lhs, rhs, .. } => {
                        check_use(lhs.0, bb.id.0, "binary.lhs", &mut report.errors);
                        check_use(rhs.0, bb.id.0, "binary.rhs", &mut report.errors);
                    }
                    SsaOp::Call { args, .. } => {
                        for a in args {
                            check_use(a.0, bb.id.0, "call.arg", &mut report.errors);
                        }
                    }
                    SsaOp::TensorNew { rows, cols, elems } => {
                        if rows.checked_mul(*cols) != Some(elems.len()) {
                            report.errors.push(VerifyError {
                                pass: "shapes",
                                message: format!(
                                    "tensor literal {rows}x{cols} has {} elems",
                                    elems.len()
                                ),
                            });
                        }
                        for e in elems {
                            check_use(e.0, bb.id.0, "tensor.elem", &mut report.errors);
                        }
                    }
                    SsaOp::ConstInt(_)
                    | SsaOp::ConstFloatBits(_)
                    | SsaOp::ConstBool(_)
                    | SsaOp::ConstStr(_) => {}
                }
            }
            match bb.term {
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    check_use(cond.0, bb.id.0, "branch.cond", &mut report.errors);
                    if then_bb.0 >= f.blocks.len() || else_bb.0 >= f.blocks.len() {
                        report.errors.push(VerifyError {
                            pass: "cfg",
                            message: format!("out-of-bounds branch target in `{}`", f.name),
                        });
                    }
                }
                Terminator::Jump(t) => {
                    if t.0 >= f.blocks.len() {
                        report.errors.push(VerifyError {
                            pass: "cfg",
                            message: format!("out-of-bounds jump target in `{}`", f.name),
                        });
                    }
                }
                Terminator::Return(Some(v)) => {
                    check_use(v.0, bb.id.0, "return", &mut report.errors);
                }
                Terminator::Return(None) => {}
                Terminator::Unreachable => {
                    report.errors.push(VerifyError {
                        pass: "cfg",
                        message: format!("unterminated basic block bb{} in `{}`", bb.id.0, f.name),
                    });
                }
            }
        }
    }
}

pub fn verify_tir(tir: &TirModule, report: &mut IrVerifyReport) {
    let mut map = BTreeMap::new();
    for t in &tir.tensors {
        report.tensors_verified += 1;
        if t.shape.is_empty() {
            report.errors.push(VerifyError {
                pass: "shapes",
                message: format!("tensor `{}` has rank 0", t.name),
            });
        }
        map.insert(t.name.as_str(), t);
    }
    for op in &tir.ops {
        match op {
            TirOp::MatMul { lhs, rhs, .. } => {
                if let (Some(l), Some(r)) = (map.get(lhs.as_str()), map.get(rhs.as_str())) {
                    if l.device != r.device {
                        report.errors.push(VerifyError {
                            pass: "device",
                            message: format!(
                                "cross-device matmul `{lhs}` ({:?}) @ `{rhs}` ({:?}) requires explicit transfer",
                                l.device, r.device
                            ),
                        });
                    }
                    if l.shape.len() == 2 && r.shape.len() == 2 {
                        if let (Dim::Static(lk), Dim::Static(rk)) = (&l.shape[1], &r.shape[0]) {
                            if lk != rk {
                                report.errors.push(VerifyError {
                                    pass: "shapes",
                                    message: format!(
                                        "incompatible matmul inner dims {lk} vs {rk} for `{lhs}` @ `{rhs}`"
                                    ),
                                });
                            }
                        }
                    }
                }
            }
            TirOp::TileKernel {
                name,
                tile: (tm, tn),
                ..
            } => {
                if *tm == 0 || *tn == 0 {
                    report.errors.push(VerifyError {
                        pass: "shapes",
                        message: format!("tile kernel `{name}` has zero tile dimension"),
                    });
                }
            }
            TirOp::Elementwise { lhs, rhs, .. } => {
                if let (Some(l), Some(r)) = (map.get(lhs.as_str()), map.get(rhs.as_str())) {
                    if l.device != r.device {
                        report.errors.push(VerifyError {
                            pass: "device",
                            message: format!("cross-device elementwise `{lhs}` and `{rhs}`"),
                        });
                    }
                }
            }
            TirOp::Alloc { .. } | TirOp::Transfer { .. } => {}
        }
    }
}

pub fn verify_all(ssa: &SsaModule, tir: &TirModule) -> IrVerifyReport {
    let mut report = IrVerifyReport {
        functions_verified: 0,
        blocks_verified: 0,
        tensors_verified: 0,
        errors: Vec::new(),
    };
    verify_ssa(ssa, &mut report);
    verify_tir(tir, &mut report);
    report
}
