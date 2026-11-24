# Phase 16 · Verified MIR to MLIR

Start from the Phase 15 phase-end commit in a separate development branch. Pin the LLVM/MLIR distribution and record tool versions, hashes and licensing. Compare a subprocess toolchain with C API integration before selecting the build boundary. Keep the existing interpreter and VM buildable with their current dependencies.

1. Inventory the typed MIR and choose scalar functions, supported control flow and one static matrix product. Write the legality table for each instruction, including evaluation order, integer traps, binary64 behavior, shape constraints and source locations.
2. Lower the accepted subset using existing func, arith, cf/scf, tensor and linalg dialects where their semantics match. Review memory layout and ownership before bufferization. Return a source-mapped diagnostic on any unsupported operation.
3. Run the pinned verifier after each stage and test deterministic dumps. Compare successful results and error behavior with MNVM on bilingual fixtures, overflow cases and incompatible shapes. Include tool discovery failures and builds without MLIR.
4. Record compile latency, peak memory and IR sizes on the same host and corpus. Gate further native lowering on the passing legality, verifier and differential suites.

Deliver the integration architecture, MIR lowering specification, dialect/pass policy, toolchain matrix and correctness report. Phase 16 admission covers verified IR. Native linking and distribution have separate acceptance criteria.
