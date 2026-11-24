# Phase 15 training inputs and execution

The trainer accepts finite binary64 training data from a regular file of at most 131072 bytes. Parsing caps the dataset at 1024 rows and each batch at eight. Source generation substitutes validated numbers into a fixed program. The only imported training module is embedded. The generated program follows the same checking and AD path as source entered at the CLI.

MNTR readers check size before decoding, verify the checksum, and validate the fixed model, rank, shape, dtype, row count, optimizer state and step count. A valid checkpoint occupies at most 16598 bytes. Finite parameters, valid moments and a bounded positive learning rate are required. Optimizer updates validate a candidate state before committing it. An invalid data record, failed update or invalid checkpoint produces a recoverable command error. Unit tests cover truncated input at every byte boundary and metadata corruption with repaired checksums. The CLI suite also verifies that rejected runs leave no output checkpoint.

Checkpoint files contain the dataset and weights in plaintext. CRC-32 detects accidental corruption. A party with write access can generate a different valid checkpoint. Use access-controlled paths and a trusted directory for publication. Concurrent saves to one output path use exclusive hard-link creation. The file data is synchronized before publication; directory durability across power loss is unverified. The per-command limits bound individual inputs. A million permitted updates can still consume substantial CPU time. Use OS-level limits for work submitted by other users.

The optional trainer forbids unsafe Rust and depends only on mn-core. Dependency lockfile scans and the compiler fuzz campaign are recorded in verification/phase15. Trainer-specific coverage comes from the decoder, optimizer and end-to-end negative tests. Hosted CI and long-running trainer fuzzing remain open.

## Inherited Phase 14 execution and input boundaries

The transform operates on resolved numerical operations. The graph extractor rejects effects, recursive call cycles, higher-order AD and operations without a derivative rule. Diagnosis uses the original expression span, including imported source. Generated code is type-checked and the complete HIR is verified before either backend executes. Untrusted bytecode still passes through the independent decoder and instruction verifier.

Expansion is bounded to 128 distinct derivative signatures per project. Per target, the graph admits 4096 nodes, 16384 visits, 32 active functions and 65536 retained primal cells. Independent per-body and aggregate budgets account for emitted expressions and typed locals. The immutable AST interpreter and MNVM use the original fuel and allocation checks. MNBC 3 admits two checked internal operations for filling a tensor and reading a flat cell. The old wire versions reject these instructions. These properties have regression coverage in the graph, emission, machine and front-end tests.

Host memory includes temporary operands, container overhead and the compiler itself. The static tape bounds do not measure peak process memory. Tensor reads can copy full buffers. Untrusted workloads need process-level limits. No new production dependency or unsafe Rust block was introduced. See TEST_VERIFICATION_REPORT.md for the tested environment, audit and fuzz results.
