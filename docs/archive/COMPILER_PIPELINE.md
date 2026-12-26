# Compiler paths

Both keyword sets share parsing, resolution, type and static shape checking and HIR verification. Check ends at typed HIR. The default runner executes validated AST. The VM path builds verified MIR, emits stack instructions, optionally fuses loads and verifies the resulting image. Compile serializes it. Verify, disasm and exec independently decode and verify the complete file. Both engines share scalar kernels, output formatting, conversion rules and tensor allocation/matmul logic.
