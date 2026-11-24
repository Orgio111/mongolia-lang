# Phase 16 · MIR to verified MLIR

The optional Cargo feature `mlir` exposes `mn emit-mlir FILE`. The ordinary build keeps its existing compiler and interpreter dependencies. Both builds accept the same source language. A feature build verifies typed MIR, admits a bounded subgraph rooted at main, and emits textual SSA. The CLI runs a version-checked mlir-opt subprocess on the complete module before writing any IR to stdout. A missing tool, illegal operation or failed verifier ends the command.

## Decision

Use a subprocess for this development interface. It avoids linking a particular LLVM C++ ABI into mn, permits independent tests without MLIR installed, and makes generated IR inspectable. An embedded C API would amortize startup but requires platform-specific libraries, initialization and lifetime management. Revisit that choice with larger programs and measurements. Rust bindings provide no advantage for this first textual boundary.

Only the CPU conformance harness executes the resulting IR, using the pinned runner and a small output/trap shim. The CLI emits IR. Existing run/build commands keep their interpreter/VM semantics. The harness is a separate process so a detected runtime trap can discard buffered output. No external source text, pointers or libraries can be named by a Mongolia program in this subset.
