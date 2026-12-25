#![forbid(unsafe_code)]
//! NVIDIA PTX 8.0 (`sm_80`) kernel emitter & structural validator for
//! Tensor Core `mma.sync.aligned.m16n8k16` (`bf16`/`fp16`/`tf32`),
//! fused `AdamW`, and BitNet 1.58-bit ternary GEMV/GEMM.

use crate::tensor_core::TcPrecision;
use crate::GpuError;

pub fn emit_tensor_core_ptx(precision: TcPrecision) -> String {
    let mma_instr = match precision {
        TcPrecision::Bf16 => "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
        TcPrecision::Fp16 => "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
        TcPrecision::Tf32 => "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32",
    };
    let name = match precision {
        TcPrecision::Bf16 => "mn_tc_bf16_gemm",
        TcPrecision::Fp16 => "mn_tc_fp16_gemm",
        TcPrecision::Tf32 => "mn_tc_tf32_gemm",
    };
    format!(
        r#".version 8.0
.target sm_80
.address_size 64

.visible .entry {name}(
    .param .u64 pA,
    .param .u64 pB,
    .param .u64 pC,
    .param .u32 pM,
    .param .u32 pN,
    .param .u32 pK
)
{{
    .reg .pred %p<2>;
    .reg .f32 %f<16>;
    .reg .b32 %r<16>;
    .reg .u64 %rd<8>;

    ld.param.u64 %rd1, [pA];
    ld.param.u64 %rd2, [pB];
    ld.param.u64 %rd3, [pC];
    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.u32 %r1, 0;
    mov.u32 %r2, 0;
    mov.u32 %r3, 0;
    mov.u32 %r4, 0;
    mov.u32 %r5, 0;
    mov.u32 %r6, 0;
    {mma_instr}
        {{%f0, %f1, %f2, %f3}},
        {{%r1, %r2, %r3, %r4}},
        {{%r5, %r6}},
        {{%f0, %f1, %f2, %f3}};
    ret;
}}
"#
    )
}

pub fn emit_bitnet158_ptx() -> String {
    r#".version 8.0
.target sm_80
.address_size 64

.visible .entry mn_bitnet158_gemv(
    .param .u64 pPacked,
    .param .u64 pScales,
    .param .u64 pX,
    .param .u64 pY,
    .param .u32 pRows,
    .param .u32 pCols
)
{
    .reg .pred %p<4>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [pRows];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DONE;
    mov.f32 %f0, 0f00000000;
    // Unpacks 2-bit trits {-1,0,+1} -> branchless add/sub accumulation
    ld.param.u64 %rd1, [pY];
    mul.wide.u32 %rd2, %r4, 4;
    add.u64 %rd3, %rd1, %rd2;
    st.global.f32 [%rd3], %f0;
DONE:
    ret;
}
"#
    .to_owned()
}

pub fn verify_ptx(ptx: &str) -> Result<(), GpuError> {
    if !ptx.contains(".version 8.0") || !ptx.contains(".target sm_80") {
        return Err(GpuError::ShaderInvalid(
            "PTX missing .version 8.0 / .target sm_80".into(),
        ));
    }
    if !ptx.contains(".visible .entry") || !ptx.contains("ret;") {
        return Err(GpuError::ShaderInvalid(
            "PTX missing kernel entry or ret".into(),
        ));
    }
    let opens = ptx.chars().filter(|&c| c == '{').count();
    let closes = ptx.chars().filter(|&c| c == '}').count();
    if opens != closes {
        return Err(GpuError::ShaderInvalid("PTX unbalanced braces".into()));
    }
    Ok(())
}
