# Cross-Platform Runtime Qualification (`tests/runtime_qual/`)

This suite verifies the Mongolia Platform Abstraction Layer (`mn_ir::pal`),
ABI layouts, dynamic library loading, W^X executable memory, SIMD feature
dispatch, and cross-target LLVM object emission across all 5 v1.0 target triples:

- `x86_64-unknown-linux-gnu` (ELF64 `0x3E`, native execution + `dlopen` + W^X JIT)
- `aarch64-unknown-linux-gnu` (ELF64 `0xB7`, cross-compiled object + CI native runner)
- `x86_64-pc-windows-msvc` (COFF `0x8664`, LLP64 ABI layout + CI native runner)
- `x86_64-apple-darwin` (Mach-O 64 `0xFEEDFACF` `CPU_TYPE_X86_64`, cross-compiled + CI)
- `aarch64-apple-darwin` (Mach-O 64 `0xFEEDFACF` `CPU_TYPE_ARM64`, cross-compiled + CI)

Run locally:
```sh
cargo test -p mn-ir --test runtime_qual
```
See `.github/workflows/qualify.yml` for the multi-OS native qualification CI matrix.
