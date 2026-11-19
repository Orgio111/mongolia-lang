# Recovery verification scope

Negative verifier tests change references, temporary metadata, types and CFG state. Byte tests exercise every truncated prefix of a valid image and re-encode accepted single-bit mutations. Resource tests run a fuel-limited back edge, fail bounded allocations and retry from fresh state. The compiler and CLI forbid unsafe Rust. Coverage-guided ASan campaigns and their limits are recorded in verification/recovery/fuzz-*.log. Leak detection was disabled for these campaigns. This recovery does not certify host isolation or all allocator failure paths.
