//! Phase 2 Universal IR pipeline tests: HIR round-trip, bilingual parity,
//! SSA dominators + verifier (positive & negative), LLVM IR, MLIR dialects,
//! AOT executable/.a/.so compilation, and AOT == JIT == VM parity.

use mn_core::{engine, frontend};
use mn_ir::{
    aot::{build_aot, AotOptions, ArtifactKind},
    emit_hir, emit_llvm, emit_mlir,
    jit::{run_jit, JitBackendUsed},
    lower_hir, lower_ssa, parse_hir,
    ssa::{
        compute_dominators, emit_ssa, BasicBlock, BlockId, Effect, SsaFn, SsaInst, SsaModule,
        SsaOp, Terminator, ValId,
    },
    tir::{emit_tir, lower_tir, Device, Dim, GradMode, Layout, TensorDesc, TirModule, TirOp},
    verify_all, verify_mlir_text, TargetTriple,
};
use std::process::Command;

#[test]
fn hir_bilingual_canonical_and_roundtrip() {
    let en = "fn add(a: i64, b: i64) -> i64 { return a + b; }\nfn main() { let x = add(20, 22); print(x); }";
    let mn = "функц add(a: бүхэл64, b: бүхэл64) -> бүхэл64 { буцаах a + b; }\nфункц main() { хувьсагч x = add(20, 22); хэвлэх(x); }";
    let hir_en = lower_hir(&frontend::parse(en).unwrap());
    let hir_mn = lower_hir(&frontend::parse(mn).unwrap());
    let txt_en = emit_hir(&hir_en);
    let txt_mn = emit_hir(&hir_mn);
    assert_eq!(txt_en, txt_mn, "EN and MN HIR must be identical");
    let reparsed = parse_hir(&txt_en).expect("parse_hir round-trip");
    assert_eq!(reparsed, hir_en);
    assert_eq!(emit_hir(&reparsed), txt_en);
}

#[test]
fn ssa_dominators_and_verifier_positive_and_negative() {
    let src = "fn main() { let mut s = 0; let mut i = 1; while i < 5 { s = s + i; i = i + 1; } if s > 3 { print(s); } else { print(0); } }";
    let p = frontend::parse(src).unwrap();
    let hir = lower_hir(&p);
    let ssa = lower_ssa(&hir);
    let tir = lower_tir(&hir);
    let rep = verify_all(&ssa, &tir);
    assert!(rep.is_ok(), "unexpected IR errors: {:?}", rep.errors);
    let idom = compute_dominators(&ssa.functions[0]);
    assert_eq!(idom[0], Some(0));
    assert!(emit_ssa(&ssa).contains("idom=bb0"));
    assert!(emit_tir(&tir).contains("mn.tir v1"));

    // Negative: undefined SSA value & broken dominance
    let bad_ssa = SsaModule {
        functions: vec![SsaFn {
            name: "bad".into(),
            params: vec![],
            result: mn_ir::hir::HirType::Unit,
            is_extern: false,
            blocks: vec![BasicBlock {
                id: BlockId(0),
                preds: vec![],
                phis: vec![],
                insts: vec![SsaInst {
                    dst: Some(ValId(1)),
                    ty: mn_ir::hir::HirType::I64,
                    effect: Effect::Pure,
                    op: SsaOp::Neg(ValId(99)),
                }],
                term: Terminator::Return(None),
            }],
            next_val: 2,
        }],
    };
    let bad_rep = verify_all(
        &bad_ssa,
        &TirModule {
            tensors: vec![],
            ops: vec![],
        },
    );
    assert!(!bad_rep.is_ok());

    // Negative: cross-device matmul + incompatible inner dims
    let bad_tir = TirModule {
        tensors: vec![
            TensorDesc {
                name: "a".into(),
                shape: vec![Dim::Static(2), Dim::Static(3)],
                dtype: "f64".into(),
                layout: Layout::RowMajor,
                device: Device::Cpu,
                grad: GradMode::None,
            },
            TensorDesc {
                name: "b".into(),
                shape: vec![Dim::Static(4), Dim::Static(2)],
                dtype: "f64".into(),
                layout: Layout::RowMajor,
                device: Device::Cuda(0),
                grad: GradMode::None,
            },
        ],
        ops: vec![TirOp::MatMul {
            lhs: "a".into(),
            rhs: "b".into(),
            out: "c".into(),
        }],
    };
    let tir_rep = verify_all(&ssa, &bad_tir);
    assert!(tir_rep.errors.iter().any(|e| e.pass == "device"));
    assert!(tir_rep.errors.iter().any(|e| e.pass == "shapes"));
}

#[test]
fn mlir_multi_dialect_and_llvm_ir_emit() {
    let src = r#"
@tile(2, 2)
kernel tile_mm(a: Tensor<f64,[4,4]>, b: Tensor<f64,[4,4]>) {
    let _c = a @ b;
}
fn main() {
    let mut x = 1;
    if x < 5 {
        x = x + 2;
    }
    print(x);
}
"#;
    let p = frontend::parse(src).unwrap();
    let hir = lower_hir(&p);
    let tir = lower_tir(&hir);
    let mlir = emit_mlir(&hir, &tir);
    let verdict = verify_mlir_text(&mlir).expect("MLIR structural verify");
    assert!(
        verdict.contains("func.") && verdict.contains("arith.") && verdict.contains("gpu."),
        "{verdict}"
    );
    assert!(mlir.contains("scf.if"), "{mlir}");

    let ll = emit_llvm(&hir, TargetTriple::X86_64LinuxGnu, Some("demo.mn"));
    assert!(ll.contains("target triple = \"x86_64-unknown-linux-gnu\""));
    assert!(ll.contains("!DICompileUnit"));
    assert!(ll.contains("@llvm.sadd.with.overflow.i64"));
}

#[test]
fn aot_jit_vm_parity_and_libs() {
    let tmp = std::env::temp_dir().join(format!("mn-ir-parity-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let src = "fn main() { print((6 * 7) + 100 - 100); }";
    let p = frontend::parse(src).unwrap();
    let checked = engine::validate(&p).unwrap();
    let vm_out = checked.mir().unwrap().compile(true).unwrap().run().unwrap();
    let hir = lower_hir(&p);

    // JIT first run (native W^X) + cached hit
    let j1 = run_jit(&checked, &hir, Some(&tmp.join("cache"))).unwrap();
    let j2 = run_jit(&checked, &hir, Some(&tmp.join("cache"))).unwrap();
    assert_eq!(j1.output, "42\n");
    assert_eq!(j2.output, "42\n");
    assert_eq!(j1.output, vm_out);
    if cfg!(all(unix, target_arch = "x86_64")) {
        assert_eq!(j1.backend, JitBackendUsed::NativeX86_64Wwx);
        assert_eq!(j2.backend, JitBackendUsed::CachedWwxHit);
        assert!(j1.machine_code_bytes > 0);
    }

    // AOT executable
    let exe = tmp.join("app_aot");
    build_aot(
        &hir,
        "app.mn",
        &exe,
        &AotOptions {
            debug_info: true,
            ..Default::default()
        },
    )
    .unwrap();
    let aot_out = Command::new(&exe).output().unwrap();
    assert!(
        aot_out.status.success(),
        "{}",
        String::from_utf8_lossy(&aot_out.stderr)
    );
    assert_eq!(String::from_utf8(aot_out.stdout).unwrap(), vm_out);

    // AOT static library (.a) and shared library (.so)
    let lib_a = tmp.join("libmn_test.a");
    let lib_so = tmp.join("libmn_test.so");
    build_aot(
        &hir,
        "app.mn",
        &lib_a,
        &AotOptions {
            kind: ArtifactKind::StaticLib,
            ..Default::default()
        },
    )
    .unwrap();
    build_aot(
        &hir,
        "app.mn",
        &lib_so,
        &AotOptions {
            kind: ArtifactKind::SharedLib,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(std::fs::metadata(&lib_a).unwrap().len() > 0);
    assert!(std::fs::metadata(&lib_so).unwrap().len() > 0);

    let _ = std::fs::remove_dir_all(&tmp);
}
