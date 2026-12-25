//! Cross-platform PAL & 5-target binary object qualification suite.

use mn_core::frontend;
use mn_ir::{
    aot::{build_aot, compile_object_for_target, AotOptions, ArtifactKind},
    lower_hir,
    pal::{
        detect_simd_dispatch, normalize_path, spawn_scoped, trap_mechanism, AbiLayout,
        MonotonicTimer,
    },
    TargetTriple,
};
use std::path::Path;

#[test]
fn native_linux_pal_qualification() {
    let t = MonotonicTimer::start();
    let results = spawn_scoped(vec![
        Box::new(|| 10i64),
        Box::new(|| 20i64),
        Box::new(|| 12i64),
    ]);
    assert_eq!(results.into_iter().sum::<i64>(), 42);
    assert!(t.elapsed_ns() > 0);
    assert_eq!(normalize_path(Path::new("./a\\b\\c.mn")), "a/b/c.mn");

    let simd = detect_simd_dispatch();
    assert!(!simd.selected_isa.is_empty());

    for triple in TargetTriple::ALL {
        let abi = AbiLayout::for_target(triple);
        assert_eq!(abi.ptr_bytes, 8);
        assert_eq!(abi.stack_align_bytes, 16);
        assert!(!trap_mechanism(triple).is_empty());
        if triple == TargetTriple::X86_64WindowsMsvc {
            assert_eq!(abi.c_long_bytes, 4); // LLP64
        } else {
            assert_eq!(abi.c_long_bytes, 8); // LP64
        }
    }

    // Native W^X executable memory test
    #[cfg(all(unix, target_arch = "x86_64"))]
    {
        // movabs rax, 42; ret
        let code = [0x48u8, 0xB8, 42, 0, 0, 0, 0, 0, 0, 0, 0xC3];
        let val = mn_ir::jit::exec_x86_64_i64(&code).unwrap();
        assert_eq!(val, 42);
    }

    // Dynamic loading test of an AOT-compiled .mn shared library exporting extern "C" fn
    #[cfg(unix)]
    {
        let tmp = std::env::temp_dir().join(format!("mn-pal-dl-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let src = "extern \"C\" fn mn_magic(x: i64) -> i64 { return x + 7; }\nfn main() {}";
        let hir = lower_hir(&frontend::parse(src).unwrap());
        let so = tmp.join("libpal_test.so");
        build_aot(
            &hir,
            "pal.mn",
            &so,
            &AotOptions {
                kind: ArtifactKind::SharedLib,
                ..Default::default()
            },
        )
        .unwrap();
        let lib = mn_ir::pal::DynLib::open(so.to_str().unwrap()).expect("dlopen AOT .so");
        let sym = lib.symbol("mn_magic").expect("dlsym mn_magic");
        let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(sym) };
        assert_eq!(f(35), 42);
        drop(lib);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

#[test]
fn cross_target_object_qualification_all_five_triples() {
    let tmp = std::env::temp_dir().join(format!("mn-xqual-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let src = "extern \"C\" fn add_i64(a: i64, b: i64) -> i64 { return a + b; }\nfn main() {}";
    let hir = lower_hir(&frontend::parse(src).unwrap());

    for triple in TargetTriple::ALL {
        let obj_path = tmp.join(format!("{}.o", triple.triple()));
        let bytes = compile_object_for_target(&hir, triple, &obj_path)
            .unwrap_or_else(|e| panic!("cross-compile {} failed: {e}", triple.triple()));
        assert!(bytes.len() > 64, "object too small for {}", triple.triple());
        match triple {
            TargetTriple::X86_64LinuxGnu => {
                assert_eq!(&bytes[..4], b"\x7fELF");
                assert_eq!(u16::from_le_bytes([bytes[18], bytes[19]]), 0x3E); // EM_X86_64
            }
            TargetTriple::Aarch64LinuxGnu => {
                assert_eq!(&bytes[..4], b"\x7fELF");
                assert_eq!(u16::from_le_bytes([bytes[18], bytes[19]]), 0xB7); // EM_AARCH64
            }
            TargetTriple::X86_64WindowsMsvc => {
                assert_eq!(u16::from_le_bytes([bytes[0], bytes[1]]), 0x8664); // IMAGE_FILE_MACHINE_AMD64
            }
            TargetTriple::X86_64AppleDarwin => {
                assert_eq!(
                    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                    0xFEEDFACF
                );
                assert_eq!(
                    u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
                    0x01000007
                ); // CPU_TYPE_X86_64
            }
            TargetTriple::Aarch64AppleDarwin => {
                assert_eq!(
                    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                    0xFEEDFACF
                );
                assert_eq!(
                    u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
                    0x0100000C
                ); // CPU_TYPE_ARM64
            }
        }
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
