## Phase 25 qualification

Historical Phase 25 evidence recorded that the committed production SBOM omitted 16 lockfile identities. The current remediation regenerates the SBOM and inventory from both locked workspaces; see SECURITY_REMEDIATION_2026-12-09.md and V1_SECURITY_AUDIT.md for historical context.

## Phase 24 development

Wrong length, extra bytes, invalid header/digest and correctly checksummed NaN inputs were rejected. Admission, cancellation and timeout tests recovered the slot. Filesystem paths and caller-supplied event objects are trusted; this in-process API shares its host process privileges.

# Phase 18 native optimization boundary

Build configuration parses four fixed numeric levels and one named contraction policy. Compiler flags are built from closed choices. A source file cannot supply arbitrary passes, target strings, instrumented profile paths or linker switches. The production driver creates and publishes artifacts using the Phase 17 private staging and exclusive link protocol. Fresh per-build objects avoid stale profile or cache reuse. The experiment scripts require a trusted host toolchain.

The SIMD specialization uses the existing bounds of sixteen cells per input/output, checks both relevant dimensions, and reuses a four-double stack array per row. All indices are small under the verifier's admission rules. Baseline x86-64 code checks AVX2 availability before entering the ISA-qualified function. Inputs can alias one another. Output must be a distinct writable buffer as established by lowering. The bridge remains private to generated code. New unsafe Rust blocks and external Cargo dependencies: zero.

The strict numerical oracle covers every admitted positive shape, non-finite data, signed zero, subnormals, two identical input pointers and untouched output tails. ASan/UBSan run separately at all four levels with normal and forced-baseline selection. The native regression suite compares error output and exit status on integer overflow, division and module diagnostics, and verifies a fused-only rounding witness. Five bounded fuzz campaigns exercise the existing frontend/VM boundary. A coverage campaign is finite and local CPU evidence does not qualify an untested architecture. LeakSanitizer thread inspection remains outside this environment's verification.

# Phase 17 native build and runtime

The AOT driver accepts checked Mongolia input. Object files, arbitrary LLVM text and user linker flags have no language entry point. Source-level identifiers map to internal function IDs. MLIR filenames use byte escaping, and diagnostic excerpts become escaped Rust literals. The tools and OS, source/output directory and compiler installation are trusted. The subprocess driver uses discrete arguments and fixes the rustup toolchain used for the generated launcher. Tool versions check compatibility. The manifest records hashes for comparison and does not authenticate tools on a user's host.

The synchronous runtime ABI restricts C pointer use to generated calls with statically verified ranks, shapes and bounded distinct vector storage. A trap unwinds only to the active C recovery frame and returns normally to Rust. The launcher releases buffered text and restores its slot before handling either result. An ASan/UBSan recovery test covers failure followed by success. LeakSanitizer could not inspect threads in this environment; leak detection was disabled for the recorded local sanitizer runs. Native executables run with ordinary host permissions. A malicious host tool, resource exhaustion of unrelated processes, abrupt termination, debug data disclosure, disk-full errors and stronger sandboxing remain external concerns.

Same-filesystem hard-link publication protects existing files, including dangling symlinks. A subprocess error before publication leaves no executable. The test suite covers a failed final link, absence of tools, concurrent writers and ordinary cleanup. Power-loss durability and cleanup after a killed compiler are unverified. Views, heap-allocated Mongolia objects and FFI are outside the admitted ABI. The existing two locked Rust dependency graphs gain no additional crates.

# Phase 16 MLIR boundary

Only closed, type-checked MIR can enter the emitter. It verifies temporary windows before indexing, checks every reachable signature, rejects recursion and backward jumps and bounds expanded instructions at 512. Both arms count towards that budget. A matrix has at most 16 binary64 cells. The emitter caps textual output and escapes file-location bytes; all function and SSA identifiers are compiler-generated. An illegal MIR instruction returns a source-mapped diagnostic. The driver starts a trusted executable directly with fixed arguments and passes generated text on stdin. Its version check distinguishes a compatibility check from executable authentication.

The conformance adapter accepts compiler-generated calls in a disposable process. It buffers output until successful return; a trap reports the code and byte span and exits the runner. Arbitrary external IR, malicious host libraries, an attacker-controlled MLIR tool and shared multi-tenant execution fall outside this boundary. Use trusted tool paths and process isolation. The project fuzz target now also attempts MIR-to-MLIR lowering; the external upstream tools are exercised by differential tests. No new Cargo dependency was needed.

# Phase 15 training inputs and execution

The trainer accepts finite binary64 training data from a regular file of at most 131072 bytes. Parsing caps the dataset at 1024 rows and each batch at eight. Source generation substitutes validated numbers into a fixed program. The only imported training module is embedded. The generated program follows the same checking and AD path as source entered at the CLI.

MNTR readers check size before decoding, verify the checksum, and validate the fixed model, rank, shape, dtype, row count, optimizer state and step count. A valid checkpoint occupies at most 16598 bytes. Finite parameters, valid moments and a bounded positive learning rate are required. Optimizer updates validate a candidate state before committing it. An invalid data record, failed update or invalid checkpoint produces a recoverable command error. Unit tests cover truncated input at every byte boundary and metadata corruption with repaired checksums. The CLI suite also verifies that rejected runs leave no output checkpoint.

Checkpoint files contain the dataset and weights in plaintext. CRC-32 detects accidental corruption. A party with write access can generate a different valid checkpoint. Use access-controlled paths and a trusted directory for publication. Concurrent saves to one output path use exclusive hard-link creation. The file data is synchronized before publication; directory durability across power loss is unverified. The per-command limits bound individual inputs. A million permitted updates can still consume substantial CPU time. Use OS-level limits for work submitted by other users.

The optional trainer forbids unsafe Rust and depends only on mn-core. Dependency lockfile scans and the compiler fuzz campaign are recorded in verification/phase15. Trainer-specific coverage comes from the decoder, optimizer and end-to-end negative tests. Hosted CI and long-running trainer fuzzing remain open.

## Inherited Phase 14 execution and input boundaries

The transform operates on resolved numerical operations. The graph extractor rejects effects, recursive call cycles, higher-order AD and operations without a derivative rule. Diagnosis uses the original expression span, including imported source. Generated code is type-checked and the complete HIR is verified before either backend executes. Untrusted bytecode still passes through the independent decoder and instruction verifier.

Expansion is bounded to 128 distinct derivative signatures per project. Per target, the graph admits 4096 nodes, 16384 visits, 32 active functions and 65536 retained primal cells. Independent per-body and aggregate budgets account for emitted expressions and typed locals. The immutable AST interpreter and MNVM use the original fuel and allocation checks. MNBC 3 admits two checked internal operations for filling a tensor and reading a flat cell. The old wire versions reject these instructions. These properties have regression coverage in the graph, emission, machine and front-end tests.

Host memory includes temporary operands, container overhead and the compiler itself. The static tape bounds do not measure peak process memory. Tensor reads can copy full buffers. Untrusted workloads need process-level limits. No new production dependency or unsafe Rust block was introduced. See TEST_VERIFICATION_REPORT.md for the tested environment, audit and fuzz results.

## Phase 20 development checkpoint

Input validation rejects invalid ordinal and unsigned-budget encodings. The per-process cap covers tensor payload; simultaneous worker processes each have an independent cap. Context shutdown after asynchronous failure requires device testing.

## Phase 21

The worker validates frame length, shape, opcode, resource limits and dispatch bounds.
Only bounded integer dimensions enter WGSL source. Install the worker and its Python
environment in trusted locations. Driver loss and hostile driver behavior remain untested.

## Phase 22

Editor requests analyze in-memory buffers only. Transport frame and aggregate document resource limits require further hardening.
