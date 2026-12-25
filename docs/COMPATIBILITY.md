# Mongolia v1.0.0 Compatibility & Stability Guarantees

## 1. Release & Edition Versioning
- **Compiler Release:** `1.0.0` (SemVer 2.0)
- **Language Edition:** `2026`
- **Stability Promise:**
  - Patch releases (`1.0.x`): bug fixes, performance improvements, and security fixes only. No breaking source, bytecode, or C ABI changes.
  - Minor releases (`1.x.0`): backwards-compatible language, stdlib, IR, and CLI additions.
  - Major releases (`2.0.0`): only boundary allowed for breaking changes.
- **Deprecation Policy:** Deprecated syntax, builtins, or CLI flags remain operational with warnings for a minimum of **2 minor releases** before removal in a major release.

## 2. MNBC Bytecode Backward Reader Matrix

`mn 1.0.0` preserves full reader and execution compatibility across every historical MNBC bytecode format (`1..=18`):

| MNBC Version | Introduced Capabilities | Reader Status in `1.0.0` |
|---|---|---|
| `v1..=v7` | Core scalars, control flow, rank-2 tensors, AD (`AdFill`/`AdCell`) | Supported (backward verified) |
| `v8` | `std::math::{exp,log,sqrt}`, `std/core.mn` & `std/math.mn` baseline | Supported (frozen legacy test) |
| `v9` | Hardware detection (`avx2`, `fma`, `avx_vnni`, `cores`, `gpu_name`, `nvcc`) | Supported |
| `v10` | Iterator protocol (`ForEnter`/`ForNext`/`ClearIter`) | Supported |
| `v11` | `TensorDyn` (rank 1..=4, `rank`, `dim`, `reshape`, `view`, `numel`) | Supported |
| `v12` | UTF-8 string byte indexing (`byte_at`) | Supported |
| `v13..=v14` | `Map<string, i64>` (`str_map`) | Supported |
| `v15` | `Vec<u8>` byte buffers (`byte_vec`, `bytes`, `from_bytes`) | Supported |
| `v16` | Process CLI & exit (`args`, `exit`) | Supported |
| `v17` | Host filesystem I/O (`read_file`, `write_file`) | Supported |
| `v18` | Universal types (`f8_e4m3`, `i4`, `trit`, `SIMD`, `Channel`, `Allocator`), `std::json`, `std::ai`, `std::ad::freeze`, `std::crypto` (SHA-256/512, HMAC-SHA256, Ed25519) | Supported (current default) |

## 3. Standard Library Legacy Freeze
`std/core.mn` and `std/math.mn` are strictly frozen to MNBC `v8`-compatible syntax (only `<` comparisons and recursion; no `>`, `while`, or `v9+` builtins) to guarantee legacy bytecode tests remain valid across `1.x`.

## 4. Platform Support Tiers

| Tier | Target Triple | Runtime / Codegen | Verification Level |
|---|---|---|---|
| **Tier 1** | `x86_64-unknown-linux-gnu` | Native AOT (LLVM/Clang), W^X JIT, VM, Interpreter, Self-hosted static zero-libc ELF64 | Natively built, executed, clean-room reproduced & Cargo-free tested |
| **Tier 1** | `wasm32-unknown-unknown` | Self-hosted WASM32 emitter & `mn bindgen --wasm`/`.wit` | Executed under Node.js v22 ESM |
| **Tier 2** | `aarch64-unknown-linux-gnu` | LLVM AOT cross-target + NEON SIMD + PAL | ELF64 `EM_AARCH64` (`0xB7`) object header & ABI verified + CI matrix |
| **Tier 2** | `x86_64-pc-windows-msvc` | LLVM AOT cross-target + PAL | COFF `0x8664` object header & ABI verified + CI matrix |
| **Tier 2** | `x86_64-apple-darwin` | LLVM AOT cross-target + PAL | Mach-O 64 `x86_64` header & ABI verified + CI matrix |
| **Tier 2** | `aarch64-apple-darwin` | LLVM AOT cross-target + NEON SIMD + PAL | Mach-O 64 `ARM64` header & ABI verified + CI matrix |

## 5. ABI & Supply-Chain Stability
- `#[repr(C)]` struct field layout and `mn_slice_u8_t` / `mn_slice_i64_t` descriptors are frozen for `1.x`.
- `mn.lock` schema `version = 1` and Ed25519 signing domain (`mn-pkg-v1:<name>@<version>:<sha256>`) are frozen for `1.x`.
