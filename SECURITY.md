# Security Policy (`mongolia-lang`)

## Supported Versions
- `1.0.x` (Active security & compatibility support)
- `0.4.x` (Historical pre-release)

## Memory & `unsafe` Audit Boundary
All workspace crates enforce `#![forbid(unsafe_code)]` except three strictly audited low-level modules:
1. `mn_core::simd` — CPU AVX2/FMA/NEON vector intrinsics with runtime feature dispatch and scalar fallbacks.
2. `mn_ir::pal` — POSIX `mmap`/`mprotect`/`munmap` and `dlopen`/`dlsym`/`dlclose` platform abstraction wrappers.
3. `mn_ir::jit` — W^X (`RW` -> `RX`) executable page transition for JIT-compiled machine code.

User-facing compiler frontends, bytecode decoder/verifier, package manager (`mn-pkg`), crypto (`mn_core::crypto`), GPU orchestration (`mn-gpu`), AI engine (`mn-ai`), LSP (`mn-lsp`), and DAP (`mn-dap`) contain zero `unsafe` blocks and reject untrusted inputs via checked arithmetic and `Result` errors.

## Supply-Chain Integrity & Cryptography
- **Pure-Rust Cryptography (`mn_core::crypto`):** FIPS 180-4 SHA-256 & SHA-512, RFC 2104 HMAC-SHA256, and RFC 8032 Ed25519 (zero external crates.io dependencies), verified against NIST, RFC 4231, and RFC 8032 §7.1 test vectors.
- **Deterministic Lockfiles (`mn.lock`):** `mn pkg verify` enforces SHA-256 digests over every locked package's manifest and `.mn` sources, plus optional Ed25519 signature verification.
- **Signed Reproducible Releases:** Release artifacts are produced deterministically (`SOURCE_DATE_EPOCH`) with double-build SHA-256 verification, SPDX 2.3 (`release/SBOM.spdx.json`), CycloneDX 1.5 (`release/SBOM.cdx.json`), SLSA v1.0 provenance statements, and Ed25519 signatures verified via `mn release verify`.
- **Self-Hosting Trust Anchor:** `scripts/clean_room_build.sh` verifies Stage-2 == Stage-3 bit-for-bit identical static ELF64 compiler output inside a sanitized environment (`env -i`).

## Vulnerability Reporting
Report suspected compiler soundness, bytecode verification, FFI boundary, or cryptographic vulnerabilities privately via GitHub Security Advisories on `Orgio111/mongolia-lang` with a minimal `.mn` or command-line reproduction. Do not include secrets or private signing keys in reports.
