# Compatibility after recovery

The recovered branch starts at the exact Phase 11 commit. No new source grammar is needed for MNVM. Old reference CLI behavior was compared byte-for-byte for 42 inputs, two diagnostic languages and both check/run. Bytecode artifacts produced by this recovery passed independent decode/verify/exec checks. The opcode table and wire layout follow the recorded MNBC 1 specification. A byte-for-byte comparison against the historical 9861455 source archive or its executable was unavailable. No identity or binary equivalence claim is made for that lost commit.
