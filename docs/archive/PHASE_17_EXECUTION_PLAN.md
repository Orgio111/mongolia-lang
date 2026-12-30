# Phase 17 · CPU object generation and linking

Start from the verified Phase 16 commit on a separate development branch. Freeze a candidate Linux x86-64 target triple, data layout, toolchain hashes and public symbol policy before introducing an object-file interface.

1. Specify an owned runtime context for buffered output and recoverable traps. Replace the conformance runner's process-exit boundary with a reviewed native ABI. Define entry and return conventions, integer conversion, tensor layout, diagnostic spans and resource cleanup.
2. Translate only legal, verified LLVM-dialect modules. Verify the translated LLVM IR before object emission. Pin compiler and linker options including floating-point contraction, symbol visibility and runtime linkage.
3. Build and run a small executable with the same arithmetic, match, matrix and failure corpus. Compare stdout, error codes, source positions and exit status with MNVM. Keep bytecode build as a distinct target.
4. Inspect object symbols and dependencies, test invalid tool paths and linker failure, measure compile latency and peak RSS, and repeat builds in independent directories. Admit each additional platform only after native execution and reproducibility evidence.

Gate the first AOT target on an ABI specification, toolchain manifest, native-vs-VM differential report, and working cleanup and installation tests. GPU, dynamic-shape bufferization and public releases require separate decisions.
