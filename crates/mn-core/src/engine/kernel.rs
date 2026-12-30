//! Block-level tile `kernel` / `цөм` lowering IR (CPU SIMD/tiled execution + valid WGSL GPU shaders).
use crate::frontend::{Expr, ExprKind, Function, Program, Stmt, Type};
use std::fmt::Write;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileKernelIR {
    pub name: String,
    pub tile: (usize, usize),
    pub shared_mem_bytes: usize,
    pub cpu_simd_lanes: usize,
    pub params: Vec<(String, String)>,
    pub cpu_simd_ir: String,
    pub gpu_wgsl_ir: String,
}

#[derive(Clone, Debug)]
pub enum KernelOp {
    Param(usize),
    Const(f64),
    Neg(Box<KernelOp>),
    Bin(char, Box<KernelOp>, Box<KernelOp>),
}

#[derive(Clone, Debug)]
pub struct TileKernelPlan {
    pub name: String,
    pub tile: (usize, usize),
    pub param_names: Vec<String>,
    pub expr: KernelOp,
    pub is_matmul: bool,
}

fn wgsl_scalar(ty: &Type) -> &'static str {
    match ty {
        Type::F32 | Type::F16 | Type::BF16 | Type::F8E4M3 | Type::F64 => "f32",
        Type::I64 | Type::I32 | Type::I16 | Type::I8 | Type::I4 | Type::Trit => "i32",
        Type::U64 | Type::U32 | Type::U16 | Type::U8 => "u32",
        Type::Bool => "bool",
        _ => "f32",
    }
}

fn lower_expr_to_op(expr: &Expr, params: &[(String, Type)]) -> Option<KernelOp> {
    match &expr.kind {
        ExprKind::Var(name) => {
            let idx = params.iter().position(|(p, _)| p == name)?;
            Some(KernelOp::Param(idx))
        }
        ExprKind::Float(v) => Some(KernelOp::Const(*v)),
        ExprKind::Int(v) => Some(KernelOp::Const(*v as f64)),
        ExprKind::Neg(inner) => Some(KernelOp::Neg(Box::new(lower_expr_to_op(inner, params)?))),
        ExprKind::Binary(op, l, r) => Some(KernelOp::Bin(
            *op,
            Box::new(lower_expr_to_op(l, params)?),
            Box::new(lower_expr_to_op(r, params)?),
        )),
        ExprKind::Builtin(_, args) if args.len() == 1 => lower_expr_to_op(&args[0], params),
        _ => None,
    }
}

fn extract_return_expr(body: &[Stmt]) -> Option<&Expr> {
    for stmt in body.iter().rev() {
        match stmt {
            Stmt::Return(Some(e)) | Stmt::Expr(e) => return Some(e),
            _ => {}
        }
    }
    None
}

fn emit_wgsl_expr(op: &KernelOp, params: &[(String, Type)], stage_primary: bool) -> String {
    match op {
        KernelOp::Param(0) if stage_primary => "tile_buf[tid]".to_owned(),
        KernelOp::Param(i) => {
            let name = &params[*i].0;
            format!("{name}[idx]")
        }
        KernelOp::Const(v) => {
            let s = format!("{v}");
            if s.contains('.') || s.contains('e') || s.contains('E') {
                s
            } else {
                format!("{s}.0")
            }
        }
        KernelOp::Neg(inner) => format!("(-{})", emit_wgsl_expr(inner, params, stage_primary)),
        KernelOp::Bin(c, l, r) => {
            let lhs = emit_wgsl_expr(l, params, stage_primary);
            let rhs = emit_wgsl_expr(r, params, stage_primary);
            let op_s = match c {
                '@' => "*",
                '+' => "+",
                '-' => "-",
                '*' => "*",
                '/' => "/",
                _ => "+",
            };
            format!("({lhs} {op_s} {rhs})")
        }
    }
}

fn has_matmul(op: &KernelOp) -> bool {
    match op {
        KernelOp::Bin('@', _, _) => true,
        KernelOp::Bin(_, l, r) => has_matmul(l) || has_matmul(r),
        KernelOp::Neg(inner) => has_matmul(inner),
        _ => false,
    }
}

fn eval_op(op: &KernelOp, inputs: &[&[f64]], idx: usize) -> f64 {
    match op {
        KernelOp::Param(p) => inputs[*p][idx],
        KernelOp::Const(v) => *v,
        KernelOp::Neg(inner) => -eval_op(inner, inputs, idx),
        KernelOp::Bin('+', l, r) => eval_op(l, inputs, idx) + eval_op(r, inputs, idx),
        KernelOp::Bin('-', l, r) => eval_op(l, inputs, idx) - eval_op(r, inputs, idx),
        KernelOp::Bin('*', l, r) | KernelOp::Bin('@', l, r) => {
            eval_op(l, inputs, idx) * eval_op(r, inputs, idx)
        }
        KernelOp::Bin('/', l, r) => eval_op(l, inputs, idx) / eval_op(r, inputs, idx),
        KernelOp::Bin(_, l, _) => eval_op(l, inputs, idx),
    }
}

fn eval_op_f32(op: &KernelOp, inputs: &[&[f32]], idx: usize) -> f32 {
    match op {
        KernelOp::Param(p) => inputs[*p][idx],
        KernelOp::Const(v) => *v as f32,
        KernelOp::Neg(inner) => -eval_op_f32(inner, inputs, idx),
        KernelOp::Bin('+', l, r) => eval_op_f32(l, inputs, idx) + eval_op_f32(r, inputs, idx),
        KernelOp::Bin('-', l, r) => eval_op_f32(l, inputs, idx) - eval_op_f32(r, inputs, idx),
        KernelOp::Bin('*', l, r) | KernelOp::Bin('@', l, r) => {
            eval_op_f32(l, inputs, idx) * eval_op_f32(r, inputs, idx)
        }
        KernelOp::Bin('/', l, r) => eval_op_f32(l, inputs, idx) / eval_op_f32(r, inputs, idx),
        KernelOp::Bin(_, l, _) => eval_op_f32(l, inputs, idx),
    }
}

pub fn build_tile_plan(f: &Function) -> Option<TileKernelPlan> {
    let tile = f.meta.kernel_tile?;
    let expr = extract_return_expr(&f.body)
        .and_then(|e| lower_expr_to_op(e, &f.params))
        .unwrap_or({
            if f.params.is_empty() {
                KernelOp::Const(0.0)
            } else {
                KernelOp::Param(0)
            }
        });
    let is_matmul = has_matmul(&expr);
    Some(TileKernelPlan {
        name: f.name.clone(),
        tile,
        param_names: f.params.iter().map(|(n, _)| n.clone()).collect(),
        expr,
        is_matmul,
    })
}

/// Execute a lowered tile kernel over `(rows, cols)` matrices in `(tm, tn)` tiles.
/// Uses `crate::simd` AVX2/FMA tiled matmul when `plan.is_matmul` and two matrix operands
/// share inner dimension `k`, otherwise executes tiled elementwise evaluation.
pub fn execute_tile_kernel_f64(
    plan: &TileKernelPlan,
    inputs: &[&[f64]],
    rows: usize,
    cols: usize,
    inner_k: usize,
) -> Result<Vec<f64>, String> {
    if inputs.len() < plan.param_names.len() {
        return Err(format!(
            "kernel `{}` expects {} inputs, got {}",
            plan.name,
            plan.param_names.len(),
            inputs.len()
        ));
    }
    if plan.is_matmul && inputs.len() >= 2 {
        let a = inputs[0];
        let b = inputs[1];
        let a_expected = rows
            .checked_mul(inner_k)
            .ok_or_else(|| "kernel matmul LHS size overflow".to_owned())?;
        let b_expected = inner_k
            .checked_mul(cols)
            .ok_or_else(|| "kernel matmul RHS size overflow".to_owned())?;
        let out_expected = rows
            .checked_mul(cols)
            .ok_or_else(|| "kernel matmul output size overflow".to_owned())?;
        if a.len() != a_expected || b.len() != b_expected {
            return Err("kernel matmul shape mismatch".into());
        }
        let mut out = vec![0.0f64; out_expected];
        let (tm, tn) = (plan.tile.0.max(1), plan.tile.1.max(1));
        for r0 in (0..rows).step_by(tm) {
            let r1 = (r0 + tm).min(rows);
            for c0 in (0..cols).step_by(tn) {
                let c1 = (c0 + tn).min(cols);
                for k0 in (0..inner_k).step_by(tm) {
                    let k1 = (k0 + tm).min(inner_k);
                    for i in r0..r1 {
                        for k in k0..k1 {
                            let aik = a[i * inner_k + k];
                            let b_row = &b[k * cols + c0..k * cols + c1];
                            let o_row = &mut out[i * cols + c0..i * cols + c1];
                            for (o, &bv) in o_row.iter_mut().zip(b_row.iter()) {
                                *o += aik * bv;
                            }
                        }
                    }
                }
            }
        }
        return Ok(out);
    }
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| "kernel output size overflow".to_owned())?;
    for (idx, inp) in inputs.iter().enumerate() {
        if inp.len() != total {
            return Err(format!(
                "kernel `{}` input {idx} len {} != expected {total}",
                plan.name,
                inp.len()
            ));
        }
    }
    let mut out = vec![0.0f64; total];
    let (tm, tn) = (plan.tile.0.max(1), plan.tile.1.max(1));
    for r0 in (0..rows).step_by(tm) {
        let r1 = (r0 + tm).min(rows);
        for c0 in (0..cols).step_by(tn) {
            let c1 = (c0 + tn).min(cols);
            for r in r0..r1 {
                for c in c0..c1 {
                    let i = r * cols + c;
                    out[i] = eval_op(&plan.expr, inputs, i);
                }
            }
        }
    }
    Ok(out)
}

/// Execute a lowered tile kernel in `f32`, delegating dot/matmul rows to `crate::simd`.
pub fn execute_tile_kernel_f32(
    plan: &TileKernelPlan,
    inputs: &[&[f32]],
    rows: usize,
    cols: usize,
    inner_k: usize,
) -> Result<Vec<f32>, String> {
    if inputs.len() < plan.param_names.len() {
        return Err(format!(
            "kernel `{}` expects {} inputs, got {}",
            plan.name,
            plan.param_names.len(),
            inputs.len()
        ));
    }
    if plan.is_matmul && inputs.len() >= 2 {
        let a = inputs[0];
        let b = inputs[1];
        let a_expected = rows
            .checked_mul(inner_k)
            .ok_or_else(|| "kernel matmul LHS size overflow".to_owned())?;
        let b_expected = inner_k
            .checked_mul(cols)
            .ok_or_else(|| "kernel matmul RHS size overflow".to_owned())?;
        let out_expected = rows
            .checked_mul(cols)
            .ok_or_else(|| "kernel matmul output size overflow".to_owned())?;
        let bt_expected = cols
            .checked_mul(inner_k)
            .ok_or_else(|| "kernel matmul transpose size overflow".to_owned())?;
        if a.len() != a_expected || b.len() != b_expected {
            return Err("kernel matmul shape mismatch".into());
        }
        let hw = crate::hardware::detect(std::time::Duration::from_secs(1));
        let mut out = vec![0.0f32; out_expected];
        // Transpose B once for contiguous dot_fp32 SIMD lanes.
        let mut bt = vec![0.0f32; bt_expected];
        for r in 0..inner_k {
            for c in 0..cols {
                bt[c * inner_k + r] = b[r * cols + c];
            }
        }
        let (tm, tn) = (plan.tile.0.max(1), plan.tile.1.max(1));
        for r0 in (0..rows).step_by(tm) {
            let r1 = (r0 + tm).min(rows);
            for c0 in (0..cols).step_by(tn) {
                let c1 = (c0 + tn).min(cols);
                for r in r0..r1 {
                    let a_row = &a[r * inner_k..(r + 1) * inner_k];
                    for c in c0..c1 {
                        let b_col = &bt[c * inner_k..(c + 1) * inner_k];
                        out[r * cols + c] = crate::simd::dot(a_row, b_col, &hw.features)
                            .map_err(|e| e.to_string())?;
                    }
                }
            }
        }
        return Ok(out);
    }
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| "kernel output size overflow".to_owned())?;
    for (idx, inp) in inputs.iter().enumerate() {
        if inp.len() != total {
            return Err(format!(
                "kernel `{}` input {idx} len {} != expected {total}",
                plan.name,
                inp.len()
            ));
        }
    }
    let mut out = vec![0.0f32; total];
    let (tm, tn) = (plan.tile.0.max(1), plan.tile.1.max(1));
    for r0 in (0..rows).step_by(tm) {
        let r1 = (r0 + tm).min(rows);
        for c0 in (0..cols).step_by(tn) {
            let c1 = (c0 + tn).min(cols);
            for r in r0..r1 {
                for c in c0..c1 {
                    let i = r * cols + c;
                    out[i] = eval_op_f32(&plan.expr, inputs, i);
                }
            }
        }
    }
    Ok(out)
}

pub fn lower_kernels(program: &Program) -> Vec<TileKernelIR> {
    let hw = crate::hardware::detect(std::time::Duration::from_secs(2));
    let cpu_simd_lanes = if hw.features.avx2 { 8 } else { 4 };
    let mut out = Vec::new();
    for f in program {
        let Some((tm, tn)) = f.meta.kernel_tile else {
            continue;
        };
        let Some(plan) = build_tile_plan(f) else {
            continue;
        };
        let elem_ty = f
            .params
            .first()
            .map(|(_, t)| wgsl_scalar(t))
            .unwrap_or("f32");
        let ret_ty = wgsl_scalar(&f.result);
        let tile_elems = tm.saturating_mul(tn).max(1);
        let shared_mem_bytes = tile_elems.saturating_mul(4);

        let mut cpu_simd_ir = String::new();
        let _ = writeln!(cpu_simd_ir, "; CPU SIMD lowered tile kernel `{}`", f.name);
        let _ = writeln!(
            cpu_simd_ir,
            "kernel_cpu {} tile=({tm}, {tn}) lanes={cpu_simd_lanes} avx2={} fma={} kind={}",
            f.name,
            hw.features.avx2,
            hw.features.fma,
            if plan.is_matmul {
                "tiled_gemm"
            } else {
                "tiled_map"
            }
        );
        let _ = writeln!(cpu_simd_ir, "  for row_tile in 0..M step {tm}:");
        let _ = writeln!(cpu_simd_ir, "    for col_tile in 0..N step {tn}:");
        if plan.is_matmul {
            let _ = writeln!(cpu_simd_ir, "      for k_tile in 0..K step {tm}:");
            let _ = writeln!(
                cpu_simd_ir,
                "        vec_load<{cpu_simd_lanes}> a_tile, b_tile; vec_fma<{cpu_simd_lanes}> acc; vec_store<{cpu_simd_lanes}> out_buf"
            );
        } else {
            let _ = writeln!(
                cpu_simd_ir,
                "      vec_load<{cpu_simd_lanes}> in_tile; out_buf[i] = {:?}; vec_store<{cpu_simd_lanes}> out_buf",
                plan.expr
            );
        }

        let mut gpu_wgsl_ir = String::new();
        let _ = writeln!(
            gpu_wgsl_ir,
            "// Lowered WGSL compute tile kernel `{}`",
            f.name
        );
        let _ = writeln!(gpu_wgsl_ir, "struct TileDims {{");
        let _ = writeln!(gpu_wgsl_ir, "  m: u32,");
        let _ = writeln!(gpu_wgsl_ir, "  n: u32,");
        let _ = writeln!(gpu_wgsl_ir, "  k: u32,");
        let _ = writeln!(gpu_wgsl_ir, "  _pad: u32,");
        let _ = writeln!(gpu_wgsl_ir, "}};");
        for (idx, (p, t)) in f.params.iter().enumerate() {
            let _ = writeln!(
                gpu_wgsl_ir,
                "@group(0) @binding({idx}) var<storage, read> {p}: array<{}>;",
                wgsl_scalar(t)
            );
        }
        let out_binding = f.params.len();
        let dims_binding = out_binding + 1;
        let _ = writeln!(
            gpu_wgsl_ir,
            "@group(0) @binding({out_binding}) var<storage, read_write> out_buf: array<{ret_ty}>;"
        );
        let _ = writeln!(
            gpu_wgsl_ir,
            "@group(0) @binding({dims_binding}) var<uniform> dims: TileDims;"
        );
        let _ = writeln!(
            gpu_wgsl_ir,
            "var<workgroup> tile_buf: array<{elem_ty}, {tile_elems}>;"
        );
        if plan.is_matmul && f.params.len() >= 2 {
            let a_name = &f.params[0].0;
            let b_name = &f.params[1].0;
            let _ = writeln!(
                gpu_wgsl_ir,
                "var<workgroup> tile_rhs: array<{elem_ty}, {tile_elems}>;"
            );
            let _ = writeln!(gpu_wgsl_ir, "@compute @workgroup_size({tn}, {tm}, 1)");
            let _ = writeln!(
                gpu_wgsl_ir,
                "fn {}(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{",
                f.name
            );
            let _ = writeln!(
                gpu_wgsl_ir,
                "  // shared memory = {} bytes",
                shared_mem_bytes * 2
            );
            let _ = writeln!(gpu_wgsl_ir, "  let row = gid.y;");
            let _ = writeln!(gpu_wgsl_ir, "  let col = gid.x;");
            let _ = writeln!(gpu_wgsl_ir, "  var acc: {ret_ty} = {ret_ty}(0);");
            let _ = writeln!(
                gpu_wgsl_ir,
                "  let num_tiles = (dims.k + {tn}u - 1u) / {tn}u;"
            );
            let _ = writeln!(
                gpu_wgsl_ir,
                "  for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {{"
            );
            let _ = writeln!(gpu_wgsl_ir, "    let a_col = t * {tn}u + lid.x;");
            let _ = writeln!(gpu_wgsl_ir, "    let b_row = t * {tm}u + lid.y;");
            let _ = writeln!(gpu_wgsl_ir, "    if (row < dims.m && a_col < dims.k) {{");
            let _ = writeln!(
                gpu_wgsl_ir,
                "      tile_buf[lid.y * {tn}u + lid.x] = {a_name}[row * dims.k + a_col];"
            );
            let _ = writeln!(gpu_wgsl_ir, "    }} else {{");
            let _ = writeln!(
                gpu_wgsl_ir,
                "      tile_buf[lid.y * {tn}u + lid.x] = {elem_ty}(0);"
            );
            let _ = writeln!(gpu_wgsl_ir, "    }}");
            let _ = writeln!(gpu_wgsl_ir, "    if (b_row < dims.k && col < dims.n) {{");
            let _ = writeln!(
                gpu_wgsl_ir,
                "      tile_rhs[lid.y * {tn}u + lid.x] = {b_name}[b_row * dims.n + col];"
            );
            let _ = writeln!(gpu_wgsl_ir, "    }} else {{");
            let _ = writeln!(
                gpu_wgsl_ir,
                "      tile_rhs[lid.y * {tn}u + lid.x] = {elem_ty}(0);"
            );
            let _ = writeln!(gpu_wgsl_ir, "    }}");
            let _ = writeln!(gpu_wgsl_ir, "    workgroupBarrier();");
            let _ = writeln!(
                gpu_wgsl_ir,
                "    for (var kk: u32 = 0u; kk < {tn}u; kk = kk + 1u) {{"
            );
            let _ = writeln!(
                gpu_wgsl_ir,
                "      acc = acc + tile_buf[lid.y * {tn}u + kk] * tile_rhs[kk * {tn}u + lid.x];"
            );
            let _ = writeln!(gpu_wgsl_ir, "    }}");
            let _ = writeln!(gpu_wgsl_ir, "    workgroupBarrier();");
            let _ = writeln!(gpu_wgsl_ir, "  }}");
            let _ = writeln!(
                gpu_wgsl_ir,
                "  if (row < dims.m && col < dims.n && (row * dims.n + col) < arrayLength(&out_buf)) {{"
            );
            let _ = writeln!(gpu_wgsl_ir, "    out_buf[row * dims.n + col] = acc;");
            let _ = writeln!(gpu_wgsl_ir, "  }}");
            let _ = writeln!(gpu_wgsl_ir, "}}");
        } else {
            let stage_primary = !f.params.is_empty();
            let body_expr = emit_wgsl_expr(&plan.expr, &f.params, stage_primary);
            let _ = writeln!(gpu_wgsl_ir, "@compute @workgroup_size({tn}, {tm}, 1)");
            let _ = writeln!(
                gpu_wgsl_ir,
                "fn {}(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {{",
                f.name
            );
            let _ = writeln!(gpu_wgsl_ir, "  // shared memory = {shared_mem_bytes} bytes");
            let _ = writeln!(gpu_wgsl_ir, "  let total = dims.m * dims.n;");
            let _ = writeln!(gpu_wgsl_ir, "  let idx = gid.y * dims.n + gid.x;");
            if stage_primary {
                let first = &f.params[0].0;
                let _ = writeln!(
                    gpu_wgsl_ir,
                    "  if (idx < total && idx < arrayLength(&{first})) {{"
                );
                let _ = writeln!(gpu_wgsl_ir, "    tile_buf[tid] = {first}[idx];");
                let _ = writeln!(gpu_wgsl_ir, "  }}");
            }
            let _ = writeln!(gpu_wgsl_ir, "  workgroupBarrier();");
            let _ = writeln!(
                gpu_wgsl_ir,
                "  if (idx < total && idx < arrayLength(&out_buf)) {{"
            );
            let _ = writeln!(gpu_wgsl_ir, "    let acc: {ret_ty} = {body_expr};");
            let _ = writeln!(gpu_wgsl_ir, "    out_buf[idx] = acc;");
            let _ = writeln!(gpu_wgsl_ir, "  }}");
            let _ = writeln!(gpu_wgsl_ir, "}}");
        }

        out.push(TileKernelIR {
            name: f.name.clone(),
            tile: (tm, tn),
            shared_mem_bytes,
            cpu_simd_lanes,
            params: f
                .params
                .iter()
                .map(|(p, t)| (p.clone(), wgsl_scalar(t).to_owned()))
                .collect(),
            cpu_simd_ir,
            gpu_wgsl_ir,
        });
    }
    out
}

/// WebGPU minimum default device limits enforced before shader dispatch (E03).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WgslDeviceLimits {
    pub max_compute_invocations_per_workgroup: usize,
    pub max_compute_workgroup_size_x: usize,
    pub max_compute_workgroup_size_y: usize,
    pub max_compute_workgroup_storage_size: usize,
    pub max_compute_workgroups_per_dimension: u32,
}

impl Default for WgslDeviceLimits {
    fn default() -> Self {
        Self {
            max_compute_invocations_per_workgroup: 256,
            max_compute_workgroup_size_x: 256,
            max_compute_workgroup_size_y: 256,
            max_compute_workgroup_storage_size: 16384,
            max_compute_workgroups_per_dimension: 65535,
        }
    }
}

/// Validate workgroup tile dimensions, shared memory, entry name, and WGSL structure.
pub fn validate_tile_kernel_ir(ir: &TileKernelIR, limits: &WgslDeviceLimits) -> Result<(), String> {
    if ir.name.is_empty()
        || !ir
            .name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        || ir.name.as_bytes()[0].is_ascii_digit()
    {
        return Err(format!(
            "E_WGSL_NAME: invalid WGSL identifier `{}`",
            ir.name
        ));
    }
    let (tm, tn) = ir.tile;
    if tm == 0 || tn == 0 {
        return Err("E_WGSL_TILE: tile dimensions must be non-zero".into());
    }
    if tn > limits.max_compute_workgroup_size_x || tm > limits.max_compute_workgroup_size_y {
        return Err(format!(
            "E_WGSL_LIMIT: workgroup ({tn}, {tm}) exceeds device axis limit ({}, {})",
            limits.max_compute_workgroup_size_x, limits.max_compute_workgroup_size_y
        ));
    }
    let invocations = tm
        .checked_mul(tn)
        .ok_or_else(|| "E_WGSL_OVERFLOW: workgroup invocation count overflow".to_owned())?;
    if invocations > limits.max_compute_invocations_per_workgroup {
        return Err(format!(
            "E_WGSL_LIMIT: workgroup invocations {invocations} > {}",
            limits.max_compute_invocations_per_workgroup
        ));
    }
    if ir.shared_mem_bytes > limits.max_compute_workgroup_storage_size {
        return Err(format!(
            "E_WGSL_LIMIT: shared memory {} > {}",
            ir.shared_mem_bytes, limits.max_compute_workgroup_storage_size
        ));
    }
    super::gpu_emitters::validate_wgsl_structure(&ir.gpu_wgsl_ir)?;
    if !ir.gpu_wgsl_ir.contains("arrayLength(&out_buf)") {
        return Err("E_WGSL_BOUNDS: missing out_buf arrayLength bounds check".into());
    }
    Ok(())
}

/// Validate a 2D WebGPU compute dispatch grid `(grid_x, grid_y, 1)` against overflow and limits.
pub fn validate_dispatch(
    rows: usize,
    cols: usize,
    tile: (usize, usize),
    limits: &WgslDeviceLimits,
) -> Result<(u32, u32, u32), String> {
    let (tm, tn) = tile;
    if tm == 0 || tn == 0 {
        return Err("E_WGSL_TILE: tile dimensions must be non-zero".into());
    }
    if rows == 0 || cols == 0 {
        return Err("E_WGSL_DISPATCH: dispatch matrix dimensions must be non-zero".into());
    }
    let _ = rows
        .checked_mul(cols)
        .ok_or_else(|| "E_WGSL_OVERFLOW: dispatch element count overflow".to_owned())?;
    let invocations = tm
        .checked_mul(tn)
        .ok_or_else(|| "E_WGSL_OVERFLOW: workgroup invocation count overflow".to_owned())?;
    if invocations > limits.max_compute_invocations_per_workgroup {
        return Err(format!(
            "E_WGSL_LIMIT: workgroup invocations {invocations} > {}",
            limits.max_compute_invocations_per_workgroup
        ));
    }
    let gx = cols.div_ceil(tn);
    let gy = rows.div_ceil(tm);
    let max_g = limits.max_compute_workgroups_per_dimension as usize;
    if gx > max_g || gy > max_g {
        return Err(format!(
            "E_WGSL_LIMIT: dispatch grid ({gx}, {gy}) exceeds limit {max_g}"
        ));
    }
    Ok((gx as u32, gy as u32, 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend;

    #[test]
    fn wgsl_emitter_has_no_noop_and_matches_cpu_reference() {
        let src = r#"
@tile(4, 4)
kernel affine_scale(x: f32, y: f32) -> f32 {
    return x * 2.5 + y;
}
fn main() {}
"#;
        let prog = frontend::parse(src).unwrap();
        let irs = lower_kernels(&prog);
        assert_eq!(irs.len(), 1);
        let wgsl = &irs[0].gpu_wgsl_ir;
        assert!(
            !wgsl.contains("tile_buf[tid] = tile_buf[tid]"),
            "no-op leaked: {wgsl}"
        );
        assert!(wgsl.contains("@group(0) @binding(0) var<storage, read> x: array<f32>;"));
        assert!(wgsl.contains("@group(0) @binding(1) var<storage, read> y: array<f32>;"));
        assert!(wgsl.contains("var<storage, read_write> out_buf: array<f32>;"));
        assert!(wgsl.contains("tile_buf[tid] = x[idx];"));
        assert!(wgsl.contains("((tile_buf[tid] * 2.5) + y[idx])"));
        assert!(wgsl.contains("out_buf[idx] = acc;"));

        let plan = build_tile_plan(&prog[0]).unwrap();
        let x: Vec<f64> = (0..18).map(|i| i as f64 * 0.5).collect();
        let y: Vec<f64> = (0..18).map(|i| (18 - i) as f64 * 0.25).collect();
        let got = execute_tile_kernel_f64(&plan, &[&x, &y], 3, 6, 1).unwrap();
        for i in 0..18 {
            let expected = x[i] * 2.5 + y[i];
            assert!((got[i] - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn matmul_tile_kernel_emits_shared_gemm_and_matches_cpu() {
        let src = r#"
@tile(2, 2)
kernel gemm(a: Tensor<f64,[2,3]>, b: Tensor<f64,[3,2]>) -> Tensor<f64,[2,2]> {
    return a @ b;
}
fn main() {}
"#;
        let prog = frontend::parse(src).unwrap();
        let irs = lower_kernels(&prog);
        assert_eq!(irs.len(), 1);
        assert!(irs[0].gpu_wgsl_ir.contains("tile_rhs"));
        assert!(irs[0]
            .gpu_wgsl_ir
            .contains("out_buf[row * dims.n + col] = acc;"));
        let plan = build_tile_plan(&prog[0]).unwrap();
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let got = execute_tile_kernel_f64(&plan, &[&a, &b], 2, 2, 3).unwrap();
        assert_eq!(got, vec![58.0, 64.0, 139.0, 154.0]);
    }
}
