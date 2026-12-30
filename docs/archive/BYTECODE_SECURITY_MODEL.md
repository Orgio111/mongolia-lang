# External image validation

Only decoding or verified MIR compilation can produce an executable. The decoder bounds the file and spends a shared table-item budget before iterating. It rejects truncated fields, unknown tags or opcodes, invalid UTF-8, excessive dimensions and trailing bytes. The verifier checks all function/constant/slot references, operand types and stack effects, call signatures, initialization, terminators and branch targets. It checks every block. Resetting locals on an edge gives every destination a fixed initial state.

Untrusted bytecode may omit source fuel events. Independent dispatch and live-value limits still apply. Programs have no FFI, network or host filesystem instructions. External artifact spans are producer-supplied metadata. Authentication and process isolation are host responsibilities. No sandbox or leak-proof claim is made.
