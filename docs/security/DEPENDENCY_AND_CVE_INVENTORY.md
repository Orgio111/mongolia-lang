# Dependency and CVE Inventory (`F02` / VXNQR-MN-034)

> Generated offline by `scripts/security/audit_dependencies.py`. Live advisory databases
> are **never** fabricated when `cargo-audit`, `cargo-deny`, or `pip-audit` are unavailable.

## External Scanner Status

| Tool | Status | Detail |
|---|---|---|
| `cargo-audit` | `NOT EXECUTED (TOOL NOT INSTALLED ON HOST)` |  |
| `cargo-deny` | `NOT EXECUTED (TOOL NOT INSTALLED ON HOST)` |  |
| `pip-audit` | `NOT EXECUTED (TOOL NOT INSTALLED ON HOST)` |  |

## Lockfile Summary

| Lockfile | SHA-256 (prefix) | Packages | Duplicate Versions | Non-Registry Git/Other Sources |
|---|---|---|---|---|
| `Cargo.lock` | `9ff5efa184f516ef…` | 28 | none | none |
| `rust_core/Cargo.lock` | `2617b17cefbac5be…` | 1 | none | none |
| `fuzz/Cargo.lock` | `7b287f57dba3f191…` | 22 | none | none |

## Known Pin Check (Offline)

Checks root `Cargo.lock` against historical remediation baseline (`serde_json >= 1.0.157`).
- `serde_json`: `['1.0.157']`

## Python (`omni_peb`) Top-Level Imports

`__future__`, `argparse`, `benchmarks`, `bs4`, `copy`, `ctypes`, `dataclasses`, `enum`, `hashlib`, `hmac`, `html`, `io`, `ipaddress`, `json`, `math`, `mmap`, `mn_dsl`, `numpy`, `omni_peb`, `os`, `pathlib`, `pickletools`, `pty`, `re`, `resource`, `select`, `shlex`, `signal`, `socket`, `struct`, `subprocess`, `sys`, `tempfile`, `threading`, `time`, `torch`, `typing`, `urllib`, `zipfile`

## Native C Runtime

- `bootstrap/runtime/mn_runtime.c` (POSIX/C11 stdlib only, zero third-party C libraries).

## Policy File

- `deny.toml` enforces RustSec advisories, permissive SPDX license allowlist, wildcard bans, and crates.io-only sources.

## Full Package Table

| Lockfile | Package | Version | SHA-256 (prefix) |
|---|---|---|---|
| `Cargo.lock` | `bytemuck` | `1.25.2` | `95832e849adfb211…` |
| `Cargo.lock` | `bytemuck_derive` | `1.12.1` | `6a1f896587b6f2c0…` |
| `Cargo.lock` | `crossbeam-channel` | `0.5.17` | `98b0cc327b5bc766…` |
| `Cargo.lock` | `crossbeam-utils` | `0.8.23` | `a31eee39dddec833…` |
| `Cargo.lock` | `itoa` | `1.0.19` | `3bd1574e617a9a6c…` |
| `Cargo.lock` | `log` | `0.4.35` | `5d15f86d12da44cd…` |
| `Cargo.lock` | `lsp-server` | `0.7.9` | `7d6ada348dbc2703…` |
| `Cargo.lock` | `memchr` | `2.8.3` | `cf8baf1c55e62ffc…` |
| `Cargo.lock` | `mn-backend-openvino` | `0.4.0-dev.3` | workspace/local |
| `Cargo.lock` | `mn-cache` | `0.4.0-dev.3` | workspace/local |
| `Cargo.lock` | `mn-cli` | `0.4.0-dev.3` | workspace/local |
| `Cargo.lock` | `mn-core` | `0.4.0-dev.3` | workspace/local |
| `Cargo.lock` | `mn-ffi` | `0.4.0-dev.3` | workspace/local |
| `Cargo.lock` | `mn-lsp` | `0.4.0-dev.3` | workspace/local |
| `Cargo.lock` | `mn-train` | `0.4.0-dev.3` | workspace/local |
| `Cargo.lock` | `mn-verify` | `0.4.0-dev.3` | workspace/local |
| `Cargo.lock` | `proc-macro2` | `1.0.107` | `985e7ec9bb745e6c…` |
| `Cargo.lock` | `quote` | `1.0.47` | `1fbf4db142a473a8…` |
| `Cargo.lock` | `serde` | `1.0.230` | `8437a8b4601ee770…` |
| `Cargo.lock` | `serde_core` | `1.0.230` | `10d1b8f4d9b0d838…` |
| `Cargo.lock` | `serde_derive` | `1.0.230` | `b0ae7ca74a3d1f19…` |
| `Cargo.lock` | `serde_json` | `1.0.157` | `debc07d7854b58df…` |
| `Cargo.lock` | `syn` | `3.0.10` | `4ae9ccbea3a7b0b0…` |
| `Cargo.lock` | `tinyvec` | `1.13.3` | `fd3ca314f692efd6…` |
| `Cargo.lock` | `unicode-ident` | `1.0.22` | `9312f7c4f6ff9069…` |
| `Cargo.lock` | `unicode-normalization` | `0.1.24` | `5033c97c4262335c…` |
| `Cargo.lock` | `unicode-script` | `0.5.8` | `383ad40bb927465e…` |
| `Cargo.lock` | `zmij` | `1.0.23` | `29666d0abbfad1e3…` |
| `rust_core/Cargo.lock` | `omni_rust_core` | `0.1.0` | workspace/local |
| `fuzz/Cargo.lock` | `arbitrary` | `1.5.0` | `3bc62ac97cc33321…` |
| `fuzz/Cargo.lock` | `bytemuck` | `1.25.2` | `95832e849adfb211…` |
| `fuzz/Cargo.lock` | `bytemuck_derive` | `1.12.1` | `6a1f896587b6f2c0…` |
| `fuzz/Cargo.lock` | `cc` | `1.11.2` | `33ef9e3e8154a45c…` |
| `fuzz/Cargo.lock` | `cfg-if` | `1.0.5` | `4e7648175b45a9a4…` |
| `fuzz/Cargo.lock` | `find-msvc-tools` | `0.1.15` | `1c66915cc5391097…` |
| `fuzz/Cargo.lock` | `getrandom` | `0.4.3` | `300e883d756b2e4e…` |
| `fuzz/Cargo.lock` | `jobserver` | `0.1.35` | `1c00acbd29eabad4…` |
| `fuzz/Cargo.lock` | `libc` | `0.2.191` | `65cd87c9a6d60536…` |
| `fuzz/Cargo.lock` | `libfuzzer-sys` | `0.4.13` | `a9fd2f41a1cba099…` |
| `fuzz/Cargo.lock` | `mn-core` | `0.4.0-dev.3` | workspace/local |
| `fuzz/Cargo.lock` | `mn-fuzz` | `0.0.0` | workspace/local |
| `fuzz/Cargo.lock` | `omni_rust_core` | `0.1.0` | workspace/local |
| `fuzz/Cargo.lock` | `proc-macro2` | `1.0.107` | `985e7ec9bb745e6c…` |
| `fuzz/Cargo.lock` | `quote` | `1.0.47` | `1fbf4db142a473a8…` |
| `fuzz/Cargo.lock` | `r-efi` | `6.0.0` | `f8dcc9c7d52a8116…` |
| `fuzz/Cargo.lock` | `shlex` | `2.0.1` | `f8fadd59c855ef20…` |
| `fuzz/Cargo.lock` | `syn` | `3.0.10` | `4ae9ccbea3a7b0b0…` |
| `fuzz/Cargo.lock` | `tinyvec` | `1.13.3` | `fd3ca314f692efd6…` |
| `fuzz/Cargo.lock` | `unicode-ident` | `1.0.22` | `9312f7c4f6ff9069…` |
| `fuzz/Cargo.lock` | `unicode-normalization` | `0.1.24` | `5033c97c4262335c…` |
| `fuzz/Cargo.lock` | `unicode-script` | `0.5.8` | `383ad40bb927465e…` |
