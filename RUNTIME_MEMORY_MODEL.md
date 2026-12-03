# Runtime ownership and budgets

Frames own operand and local vectors. Strings can borrow the image pool; binding reads copy strings and tensors using fallible allocation and charge language fuel. Arithmetic consumes its inputs. Tensor payloads are contiguous owned row-major vectors. Failed execution drops all frames and buffered output. Each tensor is limited to a checked product of one million elements, language work to one million units and output to one million bytes. Call depth is strictly below 128 and evaluated expression depth at most 128.

Additional default VM limits are four million dispatches, 250,000 live values and 32 MiB cumulative tensor payload allocations. They are configurable through Limits. The counters track logical work and payloads. Rust allocator metadata, the compiler heap, OS exhaustion and device lifetimes have no global guarantee here.
