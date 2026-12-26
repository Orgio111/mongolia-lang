# Typed MIR

A module owns a literal pool (integer, finite binary64 bits, Boolean, UTF-8 text), function signatures and one entry ID. Basic blocks use typed reusable temporary slots. Every operation records the contiguous input range and its optional output slot/type. An operation with n inputs at temporary height h consumes [h−n,h) in source order. A result occupies h−n. The verifier re-derives these fields before code generation.

A block starts with the original parameters and an empty operand stack. Bind creates the next immutable local. Jump and Branch clear block locals and transfer within the function. Branch consumes its sole Boolean. Return consumes exactly one value of the declared type. UnitReturn requires an empty stack and unit result. Every block ends in exactly one terminator. All blocks, including unreachable ones, are checked. Source programs currently lower to one block per function. Cross-edge values and SSA construction require a future block-parameter convention.

Expression nodes retain source byte spans. Lowering recovers preorder depth and fuel events from HIR subtree arities before emitting postorder operations. This preserves first-failure locations and argument evaluation order. The deterministic Rust dump includes constants, signatures, instructions, spans and temporary windows.
