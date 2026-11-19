# MNVM

Typed postorder HIR maps naturally to stack operands. Omitting register numbers shortens instructions while explicit typed temporary ranges remain in MIR. A future register design should be compared on dispatch, spills and code size. A verified immutable Executable is reusable. Each invocation gets fresh fuel, output and heap-backed frames. Returns transfer values to a caller without native recursion. Host callbacks can receive function, block, PC and source span. Traps expose innermost-first frame coordinates.
