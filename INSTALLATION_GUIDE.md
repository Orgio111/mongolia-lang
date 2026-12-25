# Install Mongolia (`.mn`)

Mongolia supports two installation paths:

1. **Cargo-free standalone install (self-hosted zero-libc `mn` binary):** requires zero `cargo` or `rustc`.
2. **From source (Stage-0 Rust seed compiler):** requires Rust `1.100.0` (pinned in `rust-toolchain.toml`) and a native linker.

## Cargo-Free Standalone Installation

Given a built or released self-hosted binary (`target/selfhost/stage3_mn` on Linux `x86_64`):

```sh
PREFIX="$HOME/.local" bash scripts/install.sh
export PATH="$HOME/.local/bin:$PATH"
mn --version
```

Upgrade an installed binary atomically without Cargo or Rust:

```sh
mn self-update /path/to/new/mn --dest "$HOME/.local/bin/mn"
```

Verify installation, compilation, execution, and upgrade in a stripped PATH without `cargo`/`rustc`:

```sh
bash scripts/test_no_cargo_env.sh
```

## Stage-0 Bootstrap & Fixed-Point Self-Hosting Build

To rebuild from source and prove the `Stage-0 -> Stage-1 -> Stage-2 -> Stage-3` fixed point (`sha256(Stage-2) == sha256(Stage-3)`):

```sh
bash scripts/build_stage0.sh
bash scripts/clean_room_build.sh
bash selfhost/verify_independence.sh
```

See `bootstrap/rust/README.md` for the Stage-0 isolation contract and `scripts/verify_reproducible.py` for Stage-0 Rust binary reproducibility.
