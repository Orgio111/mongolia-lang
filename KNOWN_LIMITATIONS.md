## Phase 25 qualification

<<<<<<< HEAD
Cargo, exact-source native binaries and target hardware were unavailable for Phase 25. See V1_RELEASE_READINESS.md for the unresolved gates.
=======
## Development branch

HIR represents one source module and straight-line statements. External hand-built ASTs must carry ordered expression spans within their enclosing function. The interpreter still executes the verified AST. Symbolic and dynamic axes have a Rust constraint interface only. Compound user types, aliases, generic instantiation, pattern matching, mutable places, VM, AD and native lowering require later implementations. Phase 10 platform, signing and public release gates remain open. The measurements in PERFORMANCE_COMPARISON.md cover one Linux host and one compiler-input fixture.

## Development branch

HIR represents one source module and straight-line statements. External hand-built ASTs must carry ordered expression spans within their enclosing function. The interpreter still executes the verified AST. Symbolic and dynamic axes have a Rust constraint interface only. Compound user types, aliases, generic instantiation, pattern matching, mutable places, VM, AD and native lowering require later implementations. Phase 10 platform, signing and public release gates remain open. The measurements in PERFORMANCE_COMPARISON.md cover one Linux host and one compiler-input fixture.

The language and resource limits below also apply to compiler 0.1.2. [Platform support](PLATFORM_SUPPORT_MATRIX.md) and [release readiness](RELEASE_READINESS.md) supersede the Phase 9 distribution status.
>>>>>>> 5eef5308bfb3846067873443bfd2537afb9974fe

## Phase 24 development

Eight-token untrained fixture; one sequence per call; host-side decoder; cooperative cancellation; no authenticated network service, distributed execution, trained-model quality or accelerator result.

# Known limits · 0.4.0-dev.3

Phase 18 performance evidence is local to one virtualized Linux AMD x86-64 host. AVX2 fallback has forced-path coverage. Non-AVX2 hardware, ARM, controlled thermal conditions, hardware counters and hosted CI remain outstanding. PGO, LTO and object reuse are isolated experiments. The opt-in fused numerical mode is specific to native matmul.

The Phase 17 native CPU target admits the Phase 16 acyclic subset only. It requires the pinned LLVM tools, Rust and a C linker to build. Execution currently has local Linux x86-64 GNU evidence. Standalone apps embed diagnostic excerpts in the selected language. General loops, strings, collection builtins, training, cross-compilation, static libc, shared-library output and GPU kernels are outside this target.

- **Generics and traits.** One scalar type parameter ranges over i64, f64, bool and string. Bounds identify a locally owned unary trait. Eager specialization checks and emits admitted variants, including unused ones. Multiple independent parameters, nested generic storage, generic tensor dtypes, source-level shape/const generics, blanket implementations, defaults, associated types and trait objects remain future work.
- **Composite data.** A record has one scalar payload. A binary enum has two variants with the same scalar payload type. Match arms invoke unary named handlers. General multi-field structs, arbitrary algebraic layouts, tuples, receiver-method syntax, recursive types and general match expressions remain open.
- **Collections and control flow.** Arrays, vectors, maps and sets currently store signed 64-bit integers. Option and Result expose fixed integer payloads. Propagation is supported in a let binding. For-loops accept one unary callback on an integer sequence. General loop bodies, arbitrary closure captures, map/filter combinators and user-defined iterator protocols are deferred.
- **Modules and packages.** Local identifier paths, lookups and re-exports work within a source tree. The compiler uses mn.toml as a project marker. Manifest dependency tables, library bundles, registries, version solving and external installation are deferred. Imported paths are checked in a trusted, stable filesystem tree.
- **Tensors and AD.** Rank-two, positive, statically known CPU f64 dimensions remain required. Zeros/ones constructors are fixed 2×2. General reshape, broadcasting, dynamic shape guards, device memory and higher-order differentiation are future work. Phase 14 supports first-order AD on unary pure functions with fixed real types. Recursion, effects, branching and discrete conversions inside the target are rejected. Checkpointing and user-defined gradient rules remain open.
- **Diagnostics and budgets.** Module filenames are available for source commands. Standalone bytecode carries combined byte offsets and frame IDs. Type/member errors sometimes span the declaration or full call. Mongolian diagnostics have English fallback details pending native review. Per-operation limits do not bound whole-process memory. See SECURITY_VERIFICATION_REPORT.md.
- **Release.** Hosted native cross-platform execution, signatures and release approval remain open. Phase 13 performance on this host includes measurable regressions. See PERFORMANCE_COMPARISON.md.

Phase 15 trains one seven-parameter 1→2→1 square-activation model on CPU f64. Each mini-batch recompiles and formats its results as text. Checkpoints embed the dataset in plaintext and require a trusted writable directory on a filesystem supporting hard links. Hosted cross-platform CI and stable v0.3 distribution remain open.

Experimental MLIR output admits acyclic closed CPU programs, 512 expanded MIR instructions, up to 16 cells per static f64 matrix, and the operations listed in MIR_TO_MLIR_LOWERING.md. The external conformance runner is verified on Linux x86-64. Native executable distribution, GPU lowering, runtime bufferization, large shapes and full standard-library lowering remain open.

## Phase 20 development checkpoint

Unverified GPU hardware. Single operation per context, synchronous pageable transfers, no pinned host buffers, cross-device copies, shared pool, or aggregate VRAM limit.

## Phase 21

Only native WebGPU on software Vulkan has executed transpose. Browser, physical
GPU, arithmetic and cross-device CUDA comparisons remain open.

## Phase 22

See LSP_PROTOCOL_SUPPORT.md and DEBUGGER_ARCHITECTURE.md for current single-document scope.
