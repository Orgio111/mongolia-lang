# AUTONOMOUS BLOCKERS & ENVIRONMENT BOUNDARIES

| ID | Area | Severity | Description | Resolution / Mitigation |
|---|---|---|---|---|
| BLK-01 | Policy / Git | Hard Boundary | Remote push, merge to `main`, git tags, and releases require explicit user approval. | All work stays on local branch `autonomous/total-rust-independence-v3` with local commits. |
| BLK-02 | Hardware / GPU | Environment | No physical NVIDIA GPU (`nvcc` absent), Vulkan ICD, or WebGPU device available in this remote Linux CPU-only VM. | GPU backends (CUDA/Vulkan/WebGPU) cannot execute physically here; runtime stays honestly marked BLOCKED for physical execution. |
| BLK-03 | OS / Platform | Environment | Host VM is Linux x86-64 only; no Windows kernel, macOS kernel, or native ARM64 Linux kernel available. | Linux x86-64 native ELF64 executes natively under `env -i`; AArch64 ELF64 and WASM32 binary emitters will be structurally verified with `readelf`/header checks; Windows/macOS native runtime execution remains honestly marked BLOCKED on hardware/OS. |
| BLK-04 | Legacy AOT Toolset | Environment | LLVM/MLIR 19.1.7 (`mlir-opt-19`, `mlir-translate-19`, `opt-19`, `llc-19`) is NOT installed. | Legacy `mn build --target cpu` cannot run here; our new self-hosted compiler bypasses LLVM/MLIR/rustc/cc/ld completely via direct native machine code emission and internal ELF64 linking. |
