//! Block-level tile `kernel` / `цөм` lowering IR (CPU SIMD + portable WGSL-like GPU IR).
use crate::frontend::{Program, Type};
use std::fmt::Write;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileKernelIR {
    pub name: String,
    pub tile: (usize, usize),
    pub shared_mem_bytes: usize,
    pub cpu_simd_lanes: usize,
    pub cpu_simd_ir: String,
    pub gpu_wgsl_ir: String,
}

fn wgsl_scalar(ty: &Type) -> &'static str {
    match ty {
        Type::F32 | Type::F16 | Type::BF16 | Type::F8E4M3 => "f32",
        Type::I64 | Type::I32 | Type::I16 | Type::I8 | Type::I4 | Type::Trit => "i32",
        Type::U64 | Type::U32 | Type::U16 | Type::U8 => "u32",
        Type::Bool => "bool",
        _ => "f32",
    }
}

pub fn lower_kernels(program: &Program) -> Vec<TileKernelIR> {
    let hw = crate::hardware::detect(std::time::Duration::from_secs(2));
    let cpu_simd_lanes = if hw.features.avx2 { 4 } else { 2 };
    let mut out = Vec::new();
    for f in program {
        let Some((tm, tn)) = f.meta.kernel_tile else {
            continue;
        };
        let shared_mem_bytes = tm.saturating_mul(tn).saturating_mul(4);
        let mut cpu_simd_ir = String::new();
        let _ = writeln!(cpu_simd_ir, "; CPU SIMD lowered tile kernel `{}`", f.name);
        let _ = writeln!(
            cpu_simd_ir,
            "kernel_cpu {} tile=({tm}, {tn}) lanes={cpu_simd_lanes} avx2={} fma={}",
            f.name, hw.features.avx2, hw.features.fma
        );
        let _ = writeln!(cpu_simd_ir, "  for row_tile in 0..M step {tm}:");
        let _ = writeln!(cpu_simd_ir, "    for col_tile in 0..N step {tn}:");
        let _ = writeln!(
            cpu_simd_ir,
            "      vec_load<{cpu_simd_lanes}> acc; vec_fma<{cpu_simd_lanes}> acc; vec_store<{cpu_simd_lanes}> acc"
        );

        let mut wgsl_params = Vec::new();
        for (idx, (p, t)) in f.params.iter().enumerate() {
            wgsl_params.push(format!(
                "@group(0) @binding({idx}) var<storage, read> {p}: array<{}>;",
                wgsl_scalar(t)
            ));
        }
        let mut gpu_wgsl_ir = String::new();
        let _ = writeln!(gpu_wgsl_ir, "// Portable WGSL tile kernel `{}`", f.name);
        for line in wgsl_params {
            let _ = writeln!(gpu_wgsl_ir, "{line}");
        }
        let _ = writeln!(
            gpu_wgsl_ir,
            "var<workgroup> tile_buf: array<f32, {}>;",
            tm.saturating_mul(tn)
        );
        let _ = writeln!(gpu_wgsl_ir, "@compute @workgroup_size({tn}, {tm}, 1)");
        let _ = writeln!(
            gpu_wgsl_ir,
            "fn {}(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {{",
            f.name
        );
        let _ = writeln!(gpu_wgsl_ir, "  // shared memory = {shared_mem_bytes} bytes");
        let _ = writeln!(gpu_wgsl_ir, "  workgroupBarrier();");
        let _ = writeln!(gpu_wgsl_ir, "  tile_buf[tid] = tile_buf[tid];");
        let _ = writeln!(gpu_wgsl_ir, "}}");

        out.push(TileKernelIR {
            name: f.name.clone(),
            tile: (tm, tn),
            shared_mem_bytes,
            cpu_simd_lanes,
            cpu_simd_ir,
            gpu_wgsl_ir,
        });
    }
    out
}
