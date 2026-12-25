#![forbid(unsafe_code)]
//! First-class Tensor IR with static/symbolic shapes, memory layouts,
//! device placement, and autodiff annotations.

use crate::hir::{HirExpr, HirModule, HirStmt, HirType};
use std::fmt::Write;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dim {
    Static(usize),
    Sym(String),
}

impl Dim {
    pub fn format(&self) -> String {
        match self {
            Self::Static(n) => n.to_string(),
            Self::Sym(s) => s.clone(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    RowMajor,
    ColMajor,
    Tiled(usize, usize),
    PackedTernary,
    PackedNf4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Cuda(u32),
    Vulkan(u32),
    WebGpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradMode {
    None,
    RequiresGrad,
    StopGrad,
    Checkpoint,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorDesc {
    pub name: String,
    pub shape: Vec<Dim>,
    pub dtype: String,
    pub layout: Layout,
    pub device: Device,
    pub grad: GradMode,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TirOp {
    MatMul {
        lhs: String,
        rhs: String,
        out: String,
    },
    Elementwise {
        op: char,
        lhs: String,
        rhs: String,
        out: String,
    },
    Transfer {
        src: String,
        dst: String,
        from: Device,
        to: Device,
    },
    Alloc {
        tensor: TensorDesc,
    },
    TileKernel {
        name: String,
        tile: (usize, usize),
        device: Device,
        grad: GradMode,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TirModule {
    pub tensors: Vec<TensorDesc>,
    pub ops: Vec<TirOp>,
}

fn device_for_placement(p: &str) -> Device {
    match p {
        "gpu" => Device::Cuda(0),
        _ => Device::Cpu,
    }
}

fn grad_for_attr(a: &str) -> GradMode {
    match a {
        "grad" => GradMode::RequiresGrad,
        "freeze" => GradMode::StopGrad,
        "checkpoint" => GradMode::Checkpoint,
        _ => GradMode::None,
    }
}

fn shape_of(ty: &HirType) -> Option<(Vec<Dim>, String)> {
    match ty {
        HirType::Tensor { rows, cols, dtype } => {
            Some((vec![Dim::Static(*rows), Dim::Static(*cols)], dtype.clone()))
        }
        HirType::TensorDyn => Some((
            vec![Dim::Sym("M".into()), Dim::Sym("N".into())],
            "f64".into(),
        )),
        _ => None,
    }
}

/// Extract Tensor IR from canonical HIR.
pub fn lower_tir(hir: &HirModule) -> TirModule {
    let mut tensors = Vec::new();
    let mut ops = Vec::new();
    let mut matmul_idx = 0usize;

    for f in &hir.functions {
        let grad = grad_for_attr(&f.ad_mode);
        let default_dev = if f.tile.is_some() {
            Device::Cuda(0)
        } else {
            Device::Cpu
        };
        if let Some((tm, tn)) = f.tile {
            ops.push(TirOp::TileKernel {
                name: f.name.clone(),
                tile: (tm, tn),
                device: default_dev,
                grad,
            });
        }
        for (pn, pt) in &f.params {
            if let Some((shape, dtype)) = shape_of(pt) {
                let desc = TensorDesc {
                    name: format!("{}::{pn}", f.name),
                    shape,
                    dtype,
                    layout: f
                        .tile
                        .map_or(Layout::RowMajor, |(m, n)| Layout::Tiled(m, n)),
                    device: default_dev,
                    grad,
                };
                tensors.push(desc.clone());
                ops.push(TirOp::Alloc { tensor: desc });
            }
        }
        let mut stack: Vec<&HirStmt> = f.body.iter().collect();
        while let Some(s) = stack.pop() {
            match s {
                HirStmt::Let {
                    name,
                    ty,
                    placement,
                    expr,
                    ..
                } => {
                    let dev = device_for_placement(placement);
                    if let Some((shape, dtype)) = ty.as_ref().and_then(shape_of) {
                        let desc = TensorDesc {
                            name: format!("{}::{name}", f.name),
                            shape,
                            dtype,
                            layout: Layout::RowMajor,
                            device: dev,
                            grad,
                        };
                        tensors.push(desc.clone());
                        ops.push(TirOp::Alloc { tensor: desc });
                    } else if let HirExpr::TensorLit(rows) = expr {
                        let desc = TensorDesc {
                            name: format!("{}::{name}", f.name),
                            shape: vec![
                                Dim::Static(rows.len()),
                                Dim::Static(rows.first().map_or(0, Vec::len)),
                            ],
                            dtype: "f64".into(),
                            layout: Layout::RowMajor,
                            device: dev,
                            grad,
                        };
                        tensors.push(desc.clone());
                        ops.push(TirOp::Alloc { tensor: desc });
                    }
                    visit_expr(expr, &f.name, &mut ops, &mut matmul_idx);
                }
                HirStmt::Assign { expr, .. } | HirStmt::Print(expr) | HirStmt::Expr(expr) => {
                    visit_expr(expr, &f.name, &mut ops, &mut matmul_idx);
                }
                HirStmt::Return(Some(expr)) => visit_expr(expr, &f.name, &mut ops, &mut matmul_idx),
                HirStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    visit_expr(cond, &f.name, &mut ops, &mut matmul_idx);
                    for st in then_body.iter().chain(else_body.iter()) {
                        stack.push(st);
                    }
                }
                HirStmt::While { cond, body } => {
                    visit_expr(cond, &f.name, &mut ops, &mut matmul_idx);
                    for st in body {
                        stack.push(st);
                    }
                }
                HirStmt::Return(None) => {}
            }
        }
    }
    TirModule { tensors, ops }
}

fn visit_expr(e: &HirExpr, fn_name: &str, ops: &mut Vec<TirOp>, matmul_idx: &mut usize) {
    if let HirExpr::Binary('@', l, r) = e {
        let ln = match l.as_ref() {
            HirExpr::Var(v) => format!("{fn_name}::{v}"),
            _ => format!("{fn_name}::tmp_l{matmul_idx}"),
        };
        let rn = match r.as_ref() {
            HirExpr::Var(v) => format!("{fn_name}::{v}"),
            _ => format!("{fn_name}::tmp_r{matmul_idx}"),
        };
        let out = format!("{fn_name}::mm{matmul_idx}");
        *matmul_idx += 1;
        ops.push(TirOp::MatMul {
            lhs: ln,
            rhs: rn,
            out,
        });
    }
}

pub fn emit_tir(tir: &TirModule) -> String {
    let mut out = String::from("mn.tir v1\n");
    for t in &tir.tensors {
        let dims = t
            .shape
            .iter()
            .map(Dim::format)
            .collect::<Vec<_>>()
            .join("x");
        let _ = writeln!(
            out,
            "tensor %{} : {}[{}] layout={:?} device={:?} grad={:?}",
            t.name, t.dtype, dims, t.layout, t.device, t.grad
        );
    }
    for op in &tir.ops {
        match op {
            TirOp::Alloc { .. } => {}
            TirOp::MatMul { lhs, rhs, out: o } => {
                let _ = writeln!(out, "  %{o} = tir.matmul %{lhs}, %{rhs}");
            }
            TirOp::Elementwise {
                op,
                lhs,
                rhs,
                out: o,
            } => {
                let _ = writeln!(out, "  %{o} = tir.elem({op}) %{lhs}, %{rhs}");
            }
            TirOp::Transfer { src, dst, from, to } => {
                let _ = writeln!(out, "  %{dst} = tir.transfer %{src} {from:?} -> {to:?}");
            }
            TirOp::TileKernel {
                name,
                tile,
                device,
                grad,
            } => {
                let _ = writeln!(
                    out,
                    "  tir.kernel @{name} tile=({}, {}) device={device:?} grad={grad:?}",
                    tile.0, tile.1
                );
            }
        }
    }
    out
}
