# C07 Native Compiler Report

## Mission

Harden and verify the existing optional native CPU compiler without widening the language contract beyond the implemented bounded MLIR/LLVM subset.

## Findings reproduced

### C07-N1 — Cross-block local read exposed an internal diagnostic

A valid VM program with a local referenced after a forward branch was rejected by the native emitter as `E_BYTECODE` with a default span. The emitter resets block-local value state at each MLIR block, so it cannot safely transport that local across the edge.

**Remediation:** reject the unsupported representation with `E_MLIR` at the originating source span and document that block arguments/SSA transport are deferred.

### C07-N2 — Native build ignored `MN_MLIR_OPT`

The `emit-mlir` path accepted an explicit `MN_MLIR_OPT`, but native AOT selected only `MN_MLIR_TOOLS` or suffixed PATH names. This made the documented tool selection contract inconsistent.

**Remediation:** native AOT now canonicalizes and validates `MN_MLIR_OPT` first for `mlir-opt`, then uses `MN_MLIR_TOOLS` for the remaining tool set and as the fallback for `mlir-opt`.

### C07-N3 — Native stdout failure lost the underlying error

The native runtime collapsed all output failures into `Native output failed`, while the VM path retained the OS error. This made diagnostics inconsistent and reduced failure evidence.

**Remediation:** allocation/output-buffer failure remains `Native output failed`; `stdout.write_all` now reports the actual I/O error. The native phase suite compares VM and native failure status/stderr through `/dev/full`.

## Result

The bounded native compiler now has explicit failure behavior at these boundaries and has local Linux x86-64 evidence for:

- typed MIR to MLIR/LLVM lowering;
- strict O0 through O3 native output;
- reference/MNVM/native status and output parity;
- recoverable arithmetic traps and source locations;
- deterministic ELF and standalone execution;
- staging cleanup, collision protection, and concurrent publication;
- external tool version/absence handling;
- explicit MLIR tool override handling.

The implementation remains `IMPLEMENTED_PARTIAL`: the native compiler is real and locally verified, but it is not a general native compiler or a cross-platform release backend.
