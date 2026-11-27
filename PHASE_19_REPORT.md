# Phase 19 development checkpoint

Parent: 5bf6df72f260ebd660a5f8ff86265c7afb1c2ac8 (Phase 18).
Status: incomplete. Candidate CUDA kernels are isolated from the production CLI.

The host arithmetic/index test passed with
`g++ -std=c++17 -Wall -Wextra -Werror -ffp-contract=off tools/cuda/host_check.cpp -o /tmp/mn19-host && /tmp/mn19-host`.
It covers the 2×2 reference matrix, excess launch lanes, four elementwise operations
and serial sum. It simulates thread indices and provides no CUDA execution evidence.

The candidate ABI uses contiguous f64 device arrays and unsigned 32-bit dimensions.
A future host adapter must validate lengths, arithmetic, opcodes, division policy,
limits and buffer aliasing before launch. The kernels require 1-D launch geometry.
Use strict floating-point settings including disabled FMA contraction.

Remaining gates include driver integration with verified bytecode, error and lifetime
handling, independent MNVM comparisons, hardware correctness and synchronized measurements.
This environment exposes no /dev/nvidia devices. No GPU timings are available.
