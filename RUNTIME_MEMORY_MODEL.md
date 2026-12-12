# Runtime ownership and budgets

Frames own operand and local values. The reference runtime stores immutable lexical bindings in a fallible stack with block checkpoints; leaving a block truncates its checkpoint, including on return, break, continue, and errors. This avoids cloning every visible tensor/string value when entering a block. Shadowing resolves from newest binding to oldest and cannot leak outside its block. Loop binders use a per-iteration checkpoint.

Strings can borrow the image pool; binding reads copy strings and tensors using fallible allocation and charge language fuel. Arithmetic consumes its inputs. Tensor payloads are contiguous owned row-major vectors. Failed execution drops all frames and buffered output. Each tensor is limited to a checked product of one million elements, language work to one million units and output to one million bytes. Call depth is strictly below 128 and evaluated expression depth at most 128.

Additional default VM limits are four million dispatches, 250,000 live values and 32 MiB cumulative tensor payload allocations. They are configurable through Limits. The counters track logical work and payloads. Rust allocator metadata, the compiler heap, OS exhaustion, native/FFI resources, device lifetimes, and asynchronous task lifetimes have no global guarantee here.

This document describes runtime value and scope boundaries only. It does not define source-level ownership, move semantics, borrowing, lifetimes, mutable references, views, or Rust-equivalent memory safety. C05-R1 verification is bounded to the reference/MNVM/MNBC behavior covered by `C05_ACCEPTANCE_DECISION.md`.
