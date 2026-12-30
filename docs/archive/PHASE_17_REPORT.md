# Phase 17 · Linux native AOT

The bounded Linux x86-64 GNU target reaches the local Phase 17 engineering gate in 0.4.0-dev.2. Branch phase-17-native-cpu starts at Phase 16 commit 87863d4e12b87282a639360b7e984b95994d70ac. The optional CLI can emit, link, install and execute a real native program. Source grammar and MNBC stay compatible. Public release and additional hardware targets are separate gates.

| Area | Result and evidence |
| --- | --- |
| Compiler and ABI | Verified MIR → LLVM dialect → verified LLVM bitcode → position-independent object → ELF PIE. See LLVM_BACKEND_ARCHITECTURE.md and NATIVE_ABI_SPECIFICATION.md. |
| Runtime | Strict small-matrix kernel, transactional output and recoverable arithmetic traps. See NATIVE_RUNTIME_INTERFACE.md and SECURITY_REVIEW.md. |
| CLI and installation | Explicit CPU target and two codegen profiles. The default build emits bytecode. LINKER_INTEGRATION.md gives installation and reproduction commands. |
| Equivalence | 26 programs × 2 profiles, comparing exact stdout, stderr and status. NATIVE_VS_VM_DIFFERENTIAL_REPORT.md identifies the corpus. |
| Reproduction | Independent paths produce identical native executable bytes on this toolchain. Tool hashes, object symbols, linked libraries, source lines and raw benchmark samples are in verification/phase17/. |
| Distribution | Linux x86-64 local execution. Hosted CI is configured. Cross-platform and public release qualification remain open. |

Review the full change with `git diff 87863d4..phase-17-native-cpu`. The compiler changes are in crates/mn-cli/src/native, its CLI dispatch and the shared mn-core MIR/MLIR emitter. Tests, benchmarks and governance evidence are listed in TEST_VERIFICATION_REPORT.md and PERFORMANCE_COMPARISON.md. Build the default feature set to omit AOT, or use a separate checkout of the named parent to reproduce Phase 16. PHASE_18_EXECUTION_PLAN.md defines the CPU optimization gate.
