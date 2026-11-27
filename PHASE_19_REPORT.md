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

## Resumed from c84b40e

Verified MNVM dispatch now calls the trusted sibling worker for six f64 tensor operations.
The CUDA Driver API worker and installation procedure are in tools/cuda.
Linux x86-64, Rust 1.100.0. The following commands exited 0:

    cargo build --workspace --locked
    tools/cuda/check_host.sh
    cargo fmt --all -- --check
    cargo test --workspace --locked
    cargo clippy --workspace --all-targets --locked -- -D warnings
    cargo build --release --workspace --locked

Three end-to-end programs matched MNVM byte-for-byte with the CPU driver double,
including English and Mongolian matrix multiplication. Injected synchronization
failure produced E_CUDA and empty stdout for both diagnostic languages.
NVRTC compiled all three kernels to compute_75 PTX; ptxas assembled the module for sm_75.
Device execution and hardware benchmarks: NOT EXECUTED. Physical hardware acceptance
is still open. See tools/cuda/README.md for the protocol, limitations and reproduction steps.
