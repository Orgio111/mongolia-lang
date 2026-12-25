# Stage-0 Rust Bootstrap Compiler (`bootstrap/rust/`)

This directory defines the **strict isolation boundary** for the Rust-based Stage-0 seed compiler of Mongolia (`.mn`).

## Contract
- **Stage-0** is built from the existing Rust workspace (`crates/mn-core`, `crates/mn-cli`, and companion crates) into `target/release/mn`.
- Its sole bootstrapping role is to compile the full zero-libc self-hosted compiler written in Mongolia itself (`selfhost/src/main.mn`) via `mn bootstrap`, producing **Stage-1** (`target/selfhost/stage1_mn`).
- **Stage-2** (`target/selfhost/stage2_mn`) is compiled by Stage-1 (`.mn` compiling itself).
- **Stage-3** (`target/selfhost/stage3_mn`) is compiled by Stage-2 under a sanitized `env -i` environment.
- Fixed-point correctness requires bit-for-bit equality: `sha256sum(stage2_mn) == sha256sum(stage3_mn)`.
- New self-hosted language features and Cargo-free user installations MUST NOT require `cargo`, `rustc`, or Rust runtime glue after Stage-1 is produced.

## Reproduction
```sh
sh scripts/build_stage0.sh
```
See `scripts/clean_room_build.sh` for the deterministic, sanitized double-build verification of Stage-2 and Stage-3.
