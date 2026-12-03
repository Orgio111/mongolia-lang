# Install the Phase 13 development compiler

The archive filename and `mn --version` identify 0.2.0-dev.3. This build targets developers validating the proposed 0.2 language surface.

## From source
Unpack the source ZIP into a fresh directory and enter mongolia-lang. Verify the file inventory with `sha256sum -c SHA256SUMS` on Linux. Install rustup and a native linker. Cargo reads rust-toolchain.toml and Cargo.lock. A fresh host needs network access or a prepared toolchain and dependency cache.

```sh
cargo build --release --workspace --locked
cargo test --workspace --locked
cargo install --locked --path crates/mn-cli
mn --version
mn run examples/phase13/mongolian --backend vm
```

## Linux x86-64 GNU package
Check the ZIP checksum against the separately delivered SHA256SUMS. Extract into a fresh trusted directory. Verify the extracted SHA256SUMS, then execute bin/mn --version. The package includes the input hashes and target in BUILD.json plus license notices. Use on a compatible GNU/Linux host. To install into a chosen directory, invoke the source repository's installers/install.sh with the extracted binary path, its BUILD.json SHA-256 and that directory. The installer checks the staged bytes and refuses to overwrite an existing executable.

The verification evidence covers the Linux x86-64 host. See COMPATIBILITY_REPORT.md for compile-only targets and hosted CI status. The stable Phase 10 distribution remains separately versioned.

For source builds of the Phase 15 trainer, run `cargo install --locked --path crates/mn-train` in the extracted source repository. Use `mn-train --help` to check the installation.

For the Phase 17 development compiler and creation of standalone Linux x86-64 GNU applications, follow LINKER_INTEGRATION.md. The optional CPU build requires the pinned external development toolchain.
