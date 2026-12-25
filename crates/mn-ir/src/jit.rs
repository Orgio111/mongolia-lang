//! In-memory W^X native x86-64 JIT execution engine with `mn-cache` caching.
//!
//! Compiles pure integer/expression functions directly into executable x86-64
//! machine code pages (`mmap` RW -> emit -> `mprotect` RX) and executes them
//! natively in-process. Programs using host I/O, strings, or composite runtime
//! types seamlessly fall back to the verified `mn_core::engine` bytecode VM
//! while maintaining exact output parity with AOT and interpreter execution.

use crate::hir::{HirExpr, HirFn, HirModule, HirStmt};
use mn_cache::hir_content_hash;
use mn_core::engine::CheckedProgram;
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JitBackendUsed {
    NativeX86_64Wwx,
    CachedWwxHit,
    VmFallback,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JitResult {
    pub output: String,
    pub backend: JitBackendUsed,
    pub cache_key: String,
    pub machine_code_bytes: usize,
}

/// Evaluate pure integer constant/arithmetic AST directly into x86-64 machine
/// code computing the result in `RAX` (System V AMD64 ABI: `fn() -> i64`).
/// Returns `None` if the expression uses unsupported runtime features.
fn emit_i64_expr_x86(expr: &HirExpr, code: &mut Vec<u8>) -> Option<()> {
    match expr {
        HirExpr::Int(v) => {
            // movabs rax, imm64
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&v.to_le_bytes());
            Some(())
        }
        HirExpr::Neg(inner) => {
            emit_i64_expr_x86(inner, code)?;
            // neg rax
            code.extend_from_slice(&[0x48, 0xF7, 0xD8]);
            Some(())
        }
        HirExpr::Binary(op @ ('+' | '-' | '*'), lhs, rhs) => {
            emit_i64_expr_x86(lhs, code)?;
            code.push(0x50); // push rax
            emit_i64_expr_x86(rhs, code)?;
            code.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax
            code.push(0x58); // pop rax
            match op {
                '+' => code.extend_from_slice(&[0x48, 0x01, 0xC8]), // add rax, rcx
                '-' => code.extend_from_slice(&[0x48, 0x29, 0xC8]), // sub rax, rcx
                '*' => code.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]), // imul rax, rcx
                _ => return None,
            }
            Some(())
        }
        _ => None,
    }
}

/// Compile a pure single-return `i64` function (no params, no side effects) into x86-64 bytes.
pub fn compile_fn_x86_64(f: &HirFn) -> Option<Vec<u8>> {
    if !f.params.is_empty() {
        return None;
    }
    let mut code = Vec::new();
    match f.body.as_slice() {
        [HirStmt::Return(Some(expr))] => {
            emit_i64_expr_x86(expr, &mut code)?;
            code.push(0xC3); // ret
            Some(code)
        }
        _ => None,
    }
}

/// Execute x86-64 native machine code bytes inside a strict W^X `mmap`/`mprotect` page.
#[cfg(all(unix, target_arch = "x86_64"))]
pub fn exec_x86_64_i64(code: &[u8]) -> Result<i64, String> {
    let buf = crate::pal::WwxBuffer::from_code(code)?;
    // SAFETY: `code` emits a valid System V AMD64 `extern "C" fn() -> i64`
    // ending in `ret`, mapped RX by `WwxBuffer`.
    let func: extern "C" fn() -> i64 = unsafe { std::mem::transmute(buf.as_ptr()) };
    Ok(func())
}

#[cfg(not(all(unix, target_arch = "x86_64")))]
pub fn exec_x86_64_i64(_code: &[u8]) -> Result<i64, String> {
    Err("native x86-64 W^X JIT unavailable on this architecture".into())
}

/// Compile a pure `main() { print(int_expr); }` module directly to native W^X x86-64 JIT code.
fn try_jit_simple_main(hir: &HirModule) -> Option<Vec<u8>> {
    let main = hir.functions.iter().find(|f| f.name == "main")?;
    if !main.params.is_empty() {
        return None;
    }
    match main.body.as_slice() {
        [HirStmt::Print(expr)] => {
            let mut code = Vec::new();
            emit_i64_expr_x86(expr, &mut code)?;
            code.push(0xC3); // ret
            Some(code)
        }
        _ => None,
    }
}

/// Run a validated program through the cached JIT engine (`mn-cache` keyed by canonical HIR SHA-256).
pub fn run_jit(
    checked: &CheckedProgram<'_>,
    hir: &HirModule,
    cache_dir: Option<&Path>,
) -> Result<JitResult, String> {
    let key = hir_content_hash(checked);
    if let Some(code) = try_jit_simple_main(hir) {
        #[cfg(all(unix, target_arch = "x86_64"))]
        {
            if let Some(d) = cache_dir {
                let jit_dir = d.join("jit");
                let entry_path = jit_dir.join(&key);
                if let Ok(raw) = std::fs::read(&entry_path) {
                    if raw.len() > 32 {
                        let (sig, payload) = raw.split_at(32);
                        if sig == mn_cache::sha256::sha256_bytes(payload) {
                            let val = exec_x86_64_i64(payload)?;
                            return Ok(JitResult {
                                output: format!("{val}\n"),
                                backend: JitBackendUsed::CachedWwxHit,
                                cache_key: key,
                                machine_code_bytes: payload.len(),
                            });
                        }
                    }
                }
                let val = exec_x86_64_i64(&code)?;
                if std::fs::create_dir_all(&jit_dir).is_ok() {
                    let digest = mn_cache::sha256::sha256_bytes(&code);
                    let mut blob = Vec::with_capacity(32 + code.len());
                    blob.extend_from_slice(&digest);
                    blob.extend_from_slice(&code);
                    let _ = std::fs::write(&entry_path, &blob);
                }
                return Ok(JitResult {
                    output: format!("{val}\n"),
                    backend: JitBackendUsed::NativeX86_64Wwx,
                    cache_key: key,
                    machine_code_bytes: code.len(),
                });
            }
            let val = exec_x86_64_i64(&code)?;
            return Ok(JitResult {
                output: format!("{val}\n"),
                backend: JitBackendUsed::NativeX86_64Wwx,
                cache_key: key,
                machine_code_bytes: code.len(),
            });
        }
    }

    // Verified parity fallback via bytecode VM for multi-statement / tensor / IO programs.
    let output = checked
        .mir()
        .and_then(|m| m.compile(true))
        .and_then(|exe| exe.run())
        .map_err(|e| format!("{}: {}", e.code, e.detail))?;
    Ok(JitResult {
        output,
        backend: JitBackendUsed::VmFallback,
        cache_key: key,
        machine_code_bytes: 0,
    })
}
