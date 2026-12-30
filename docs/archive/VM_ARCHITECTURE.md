# MNVM

Typed postorder HIR maps naturally to stack operands. Omitting register numbers shortens instructions while explicit typed temporary ranges remain in MIR. A future register design should be compared on dispatch, spills and code size. A verified immutable Executable is reusable. Each invocation gets fresh fuel, output and heap-backed frames. Returns transfer values to a caller without native recursion. Host callbacks can receive function, block, PC and source span. Traps expose innermost-first frame coordinates.

C02 MNBC v4 uses absolute local slots at CFG joins and a stack of nested integer-sequence iteration states. `ForEnter` and `ForNext` preserve loop state across branches; `ClearIter` implements `break`; `continue` targets the transition block. The verifier checks loop block targets, local-slot bounds, and terminal `Unreachable` blocks before execution.

C03 MNBC v5 adds an arity operand to `Data(operation, layout, arity)`. The VM verifies arity before consuming stack values and stores immutable record fields in declaration order. Legacy single-field nominal images remain decodable under MNBC 1-4. Multi-field records are not lowered through the MLIR/native path.

C05 MNBC v6 adds `Take(slot)` for the bounded explicit immutable move subset. The verifier allows only local/parameter string and rank-2 tensor slots, tracks definite moved state, and rejects reads or repeated takes after consumption. The executor uses a separate moved bitmap so a valid `Unit` value is never confused with a moved slot. This is not a general ownership or borrowing verifier.

The verifier also performs CFG definite-local dataflow: a local read is accepted only when initialized on every reachable predecessor path. Runtime local, constant, function, block, instruction, call-target, and stack accesses return bytecode diagnostics instead of panicking on malformed images. Codec item-count accumulation uses checked arithmetic. These hardening paths are covered by the machine regression suite; malformed externally loaded bytecode remains untrusted and must pass verification before execution.
