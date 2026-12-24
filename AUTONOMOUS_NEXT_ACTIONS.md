# AUTONOMOUS NEXT ACTIONS (Post-Session Roadmap)

All authorized Linux x86-64 implementation, self-hosting bootstrap, Rust/C/Cargo/Python removal, and qualification tasks (U00–U20) are complete on local branch `autonomous/total-rust-independence-v3`. Recommended follow-up actions for the maintainer:

1. **Review & Merge / Tag Approval (`BLK-01`)**:
   - Inspect `git log main..autonomous/total-rust-independence-v3` and run `bash selfhost/verify_independence.sh`.
   - When ready, merge `autonomous/total-rust-independence-v3` into `main`, archive a signed release copy of `stage3_mn` (`SHA-256: 820e75f996af5d8e03ebab7c36ad5913815068bb917d62822e238f1d548d0f91`) as an official seed binary so clean machines can bootstrap `stage3_mn -> stage4_mn` directly without compiling Stage 0 Rust first, and push to GitHub.
2. **Native Allocator Free-List Recycling**:
   - `runtime_native.mn` currently uses a deterministic `mmap`-backed bump allocator with O(1) in-place COW mutation (`rc == 1`). Adding size-class free-list recycling when `rc` drops to `0` will reduce kernel `mmap` page-fault time during Stage 1 -> Stage 2 compilation (currently ~63s wall time vs ~26s Stage 2 -> Stage 3).
3. **Native Multi-OS & Physical ARM64 Runners (`BLK-03`)**:
   - Execute the generated `aarch64-linux` ELF64 output from `codegen_aarch64.mn` on a physical ARM64 Linux host (or QEMU `qemu-aarch64`) and port `runtime_native.mn` syscall wrappers to AArch64 (`svc #0`), macOS Mach-O/Darwin, and Windows PE64 (`ntdll`/`kernel32`).
4. **Hardware GPU Backends (`BLK-02`)**:
   - On hosts equipped with NVIDIA CUDA, Vulkan, or WebGPU hardware, wire `std::device` and `std::tensor` in the self-hosted native runtime to kernel ioctl / driver command buffers (or optional dynamic driver handles) and validate against physical GPU conformance tests.
5. **Register Allocation & SIMD Vectorization Enhancements (`U11`/`U15`)**:
   - Extend `codegen_x86_64.mn` from stack-slot virtual register lowering with scratch-register caching to linear-scan/graph-coloring physical register allocation and AVX2 packed `f64x4` tensor kernels (`matmul` already executes 1,000 `4x4` iterations in `4.6ms`).
