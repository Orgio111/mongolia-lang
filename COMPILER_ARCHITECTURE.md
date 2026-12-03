# Phase 13 compiler architecture
The existing mn-cli and mn-core crates remain the two workspace members. The CLI opens a root file and supplies a constrained identifier-to-file reader. Sources in mn-core owns ordered source texts and maps module-relative UTF-8 spans into the single debug-offset space. Diamond imports reuse a parsed unit. Built-in module lookup precedes user file lookup.

The lexer feeds the monomorphic parser directly for legacy source. Project syntax additionally parses module headers, nominal declarations, traits and bounded templates. Resolve imported names and public edges, assign nominal identities, generate concrete constructor/accessor signatures, select trait implementations and specialize generic calls. Type checking builds typed HIR, with both enum handler IDs and the iteration callback explicitly resolved. Generated constructor origins identify the declaration. The interpreter consumes the validated AST; MIR emission, optional literal fusion, mandatory bytecode verification and MNVM share the same closed types. HIR verification independently checks callback signatures and propagation return types.

MNBC 1 keeps its original encoding for representable programs. MNBC 2 adds type tags 6–12 for fixed arrays, integer vector/map/set, Option, Result and nominal layouts. Opcode 26 calls a checked builtin by numeric ID and arity. Opcode 27 constructs or projects one nominal layout. Opcode 28 invokes one of two verified unary handlers. Opcode 29 implements the fallthrough or early return of a propagation binding. Opcode 30 visits a verified unary callback for a sequence. Each instruction has verified inputs and a source span. An iteration continuation retains immutable data and its next index in the calling frame. Calls still obey instruction, depth and fuel limits. An MNBC 1 header rejects extension operations and types.

The index derives from module/declaration order and is local to the image. Independent compilation, dynamic linking and persistent stable nominal IDs require another ABI design. CLI module filenames are available during source execution. Saved images have combined offsets and frame IDs without a filename table.

Phase 14 records derivative requests during type checking, expands each checked primal into a bounded ordered graph, emits a derivative function, and validates the complete HIR before execution or MIR lowering. See DIFFERENTIABLE_IR.md for invariants and AUTODIFF_MEMORY_MODEL.md for bounds.

The optional mn-train Cargo binary depends on mn-core. It binds finite numeric data into a bounded batch loss, type checks the resulting source, and invokes either the interpreter or MNVM. The model graph is Mongolia source in std/nn.mn. The host runner owns model state and I/O. Compiling each mini-batch incurs the cost reported in PERFORMANCE_COMPARISON.md.

Phase 16 adds an optional textual lowering from verified MIR alongside the existing bytecode path. MLIR_INTEGRATION_ARCHITECTURE.md records the dependency boundary and DIALECT_AND_PASS_POLICY.md defines verification.

Phase 17 adds a Linux x86-64 GNU ELF target to the optional compiler. LLVM_BACKEND_ARCHITECTURE.md describes verified MIR admission, SSA and debug lowering, object emission and linking. NATIVE_RUNTIME_INTERFACE.md defines the private trap and matrix kernel ABI.

Phase 18 native CPU optimization levels, strict floating-point defaults and the optional fused matmul contract are specified in CPU_OPTIMIZATION_SPECIFICATION.md. See PHASE_18_REPORT.md for local verification and performance scope.
