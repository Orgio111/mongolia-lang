#![warn(unsafe_code)]
//! Universal multi-level IR pipeline for Mongolia (`.mn`):
//! `AST -> HIR (canonical bilingual) -> SSA IR (CFG/Phi/dominators) + Tensor IR`
//! with verifiers, LLVM IR (`.ll`), MLIR multi-dialect emission, AOT native build,
//! in-memory W^X x86-64 JIT execution, and cross-platform PAL.

pub mod aot;
pub mod hir;
#[allow(unsafe_code)]
pub mod jit;
pub mod llvm;
pub mod mlir;
#[allow(unsafe_code)]
pub mod pal;
pub mod ssa;
pub mod tir;
pub mod verify;

pub use hir::{emit_hir, lower_hir, parse_hir, HirModule};
pub use llvm::{emit_llvm, TargetTriple};
pub use mlir::{emit_mlir, verify_mlir_text};
pub use ssa::{compute_dominators, lower_ssa, SsaModule};
pub use tir::{Device, Dim, GradMode, Layout, TirModule};
pub use verify::{verify_all, IrVerifyReport, VerifyError};
