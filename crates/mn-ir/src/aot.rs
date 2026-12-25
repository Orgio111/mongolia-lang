#![forbid(unsafe_code)]
//! Ahead-Of-Time (AOT) native compilation backend:
//! lowers `HirModule` -> LLVM IR (`.ll`) + C ABI runtime shim -> `clang -O3`
//! producing standalone executables, static libraries (`.a`), or shared libraries (`.so`/`.dylib`/`.dll`).

use crate::hir::HirModule;
use crate::llvm::{emit_llvm, TargetTriple};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArtifactKind {
    Executable,
    StaticLib,
    SharedLib,
}

#[derive(Clone, Debug)]
pub struct AotOptions {
    pub target: TargetTriple,
    pub kind: ArtifactKind,
    pub opt_level: u8,
    pub debug_info: bool,
    pub link_libs: Vec<String>,
    pub link_dirs: Vec<PathBuf>,
}

impl Default for AotOptions {
    fn default() -> Self {
        Self {
            target: TargetTriple::host(),
            kind: ArtifactKind::Executable,
            opt_level: 3,
            debug_info: false,
            link_libs: Vec::new(),
            link_dirs: Vec::new(),
        }
    }
}

const RT_SHIM_C: &str = r#"#include <stdint.h>
#include <stdio.h>
#include <inttypes.h>

void mn_print_i64(int64_t x) { printf("%" PRId64 "\n", x); }
void mn_print_f64(double x) {
    if (x == (double)(int64_t)x && x > -1e15 && x < 1e15) {
        printf("%.1f\n", x);
    } else {
        printf("%.15g\n", x);
    }
}
void mn_print_bool(int64_t x) { puts(x ? "true" : "false"); }
void mn_print_str(const char *s) { puts(s ? s : ""); }

extern void mn_user_main(void);

#ifdef MN_EMIT_MAIN
int main(void) {
    mn_user_main();
    return 0;
}
#endif
"#;

fn find_clang() -> Option<String> {
    for c in ["clang", "clang-18", "clang-19"] {
        if Command::new(c)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return Some(c.into());
        }
    }
    None
}

/// Compile `hir` via LLVM IR and `clang` into the requested native artifact.
pub fn build_aot(
    hir: &HirModule,
    source_name: &str,
    out_path: &Path,
    opts: &AotOptions,
) -> Result<PathBuf, String> {
    let clang = find_clang().ok_or_else(|| "clang toolchain not found on PATH".to_owned())?;
    let tmp = std::env::temp_dir().join(format!(
        "mn-aot-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    fs::create_dir_all(&tmp).map_err(|e| format!("aot tmpdir: {e}"))?;
    let res = (|| -> Result<PathBuf, String> {
        let ll_path = tmp.join("mod.ll");
        let shim_path = tmp.join("shim.c");
        let mod_obj = tmp.join("mod.o");
        let shim_obj = tmp.join("shim.o");

        let dbg = if opts.debug_info {
            Some(source_name)
        } else {
            None
        };
        let ll = emit_llvm(hir, opts.target, dbg);
        fs::write(&ll_path, &ll).map_err(|e| format!("write mod.ll: {e}"))?;
        fs::write(&shim_path, RT_SHIM_C).map_err(|e| format!("write shim.c: {e}"))?;

        let target_flag = format!("--target={}", opts.target.triple());
        let opt_flag = format!("-O{}", opts.opt_level.min(3));
        let mut c1 = Command::new(&clang);
        c1.args(["-x", "ir", &opt_flag, "-c", &target_flag]);
        if opts.debug_info {
            c1.arg("-g");
        }
        if opts.kind == ArtifactKind::SharedLib {
            c1.arg("-fPIC");
        }
        c1.arg(&ll_path).arg("-o").arg(&mod_obj);
        let o1 = c1.output().map_err(|e| format!("clang mod.ll: {e}"))?;
        if !o1.status.success() {
            return Err(format!(
                "clang failed on LLVM IR: {}",
                String::from_utf8_lossy(&o1.stderr)
            ));
        }

        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("create output dir: {e}"))?;
            }
        }

        match opts.kind {
            ArtifactKind::StaticLib => {
                let mut c2 = Command::new(&clang);
                c2.args([opt_flag.as_str(), "-c", target_flag.as_str()]);
                c2.arg(&shim_path).arg("-o").arg(&shim_obj);
                let o2 = c2.output().map_err(|e| format!("clang shim.c: {e}"))?;
                if !o2.status.success() {
                    return Err(format!(
                        "clang shim failed: {}",
                        String::from_utf8_lossy(&o2.stderr)
                    ));
                }
                let ar = Command::new("ar")
                    .args(["rcs"])
                    .arg(out_path)
                    .arg(&mod_obj)
                    .arg(&shim_obj)
                    .output()
                    .map_err(|e| format!("ar: {e}"))?;
                if !ar.status.success() {
                    return Err(format!(
                        "ar failed: {}",
                        String::from_utf8_lossy(&ar.stderr)
                    ));
                }
            }
            ArtifactKind::SharedLib => {
                let mut c2 = Command::new(&clang);
                c2.args([opt_flag.as_str(), "-shared", "-fPIC", target_flag.as_str()]);
                c2.arg(&mod_obj).arg(&shim_path).arg("-o").arg(out_path);
                for dir in &opts.link_dirs {
                    c2.arg(format!("-L{}", dir.display()));
                }
                for lib in &opts.link_libs {
                    c2.arg(format!("-l{lib}"));
                }
                let o2 = c2.output().map_err(|e| format!("clang shared: {e}"))?;
                if !o2.status.success() {
                    return Err(format!(
                        "clang -shared failed: {}",
                        String::from_utf8_lossy(&o2.stderr)
                    ));
                }
            }
            ArtifactKind::Executable => {
                let mut c2 = Command::new(&clang);
                c2.args([opt_flag.as_str(), "-DMN_EMIT_MAIN", target_flag.as_str()]);
                if opts.debug_info {
                    c2.arg("-g");
                }
                c2.arg(&mod_obj).arg(&shim_path);
                for dir in &opts.link_dirs {
                    c2.arg(format!("-L{}", dir.display()));
                    c2.arg(format!("-Wl,-rpath,{}", dir.display()));
                }
                for lib in &opts.link_libs {
                    c2.arg(format!("-l{lib}"));
                }
                c2.arg("-o").arg(out_path);
                let o2 = c2.output().map_err(|e| format!("clang link: {e}"))?;
                if !o2.status.success() {
                    return Err(format!(
                        "clang link failed: {}",
                        String::from_utf8_lossy(&o2.stderr)
                    ));
                }
            }
        }
        Ok(out_path.to_path_buf())
    })();
    let _ = fs::remove_dir_all(&tmp);
    res
}

/// Cross-compile LLVM IR to a target object file (`.o` / `.obj`) for runtime qualification.
pub fn compile_object_for_target(
    hir: &HirModule,
    target: TargetTriple,
    out_obj: &Path,
) -> Result<Vec<u8>, String> {
    let clang = find_clang().ok_or_else(|| "clang not found".to_owned())?;
    let ll = emit_llvm(hir, target, None);
    let tmp = std::env::temp_dir().join(format!(
        "mn-xobj-{}-{}.ll",
        std::process::id(),
        target.triple()
    ));
    fs::write(&tmp, &ll).map_err(|e| e.to_string())?;
    let target_flag = format!("--target={}", target.triple());
    let out = Command::new(clang)
        .args(["-x", "ir", "-O2", "-c", &target_flag])
        .arg(&tmp)
        .arg("-o")
        .arg(out_obj)
        .output()
        .map_err(|e| format!("clang cross-compile: {e}"))?;
    let _ = fs::remove_file(&tmp);
    if !out.status.success() {
        return Err(format!(
            "clang cross-compile ({}) failed: {}",
            target.triple(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    fs::read(out_obj).map_err(|e| e.to_string())
}
