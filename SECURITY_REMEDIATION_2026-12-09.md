# Mongolia-lang current security remediation

Date: 2026-12-09

Scope: current `main` source at `95a71f7434083198910a448170dd06f32cdc6463`, plus local remediation changes. Historical audit statements are not treated as current evidence unless rechecked.

## Status

Release gate: **HOLD**.

The local default workspace and `.mn` conformance checks pass. Public release remains blocked by the hosted billing lock, unsigned release artifacts, missing hosted provenance, and unexecuted native-platform/leak qualification. The previously observed yanked `serde` versions were updated to `1.0.230` in the lockfile and release inventory.

## Fixed and verified in this change

| Area | Change | Evidence |
|---|---|---|
| SBOM identity | Regenerated production SBOM and dependency inventory from both locked workspaces. Added current package/license policy and third-party notices. | `scripts/release/inventory.py`; `scripts/release/check_sbom.py` passed: 28 registry identities, 23 production packages, 39 notices. |
| LSP framing | Replaced `lsp-server::Connection::stdio()` transport with bounded local framing. `Content-Length` is checked before allocation; headers and frames have caps. Reader/writer queues are bounded. | `crates/mn-lsp/src/main.rs`; `cargo test -p mn-lsp --locked`: 4 passed. |
| LSP regression | Added oversized-frame and valid-frame parser tests. | `rejects_oversized_frame_before_allocation`, `reads_valid_frame`. |
| MLIR CI | Default workspace test/clippy no longer enable optional OpenVINO SDK through `--all-features`; explicit MLIR build remains. | `.github/workflows/ci.yml`. |
| Distribution trigger | Trigger pattern now includes current `v0.4.0-dev.*` development releases. `version.py` still requires exact tag identity. | `.github/workflows/distribution.yml`, `scripts/release/version.py`. |
| Legacy CI | Pinned checkout, disabled persisted credentials, set read-only permissions, and enabled locked workspace build/test. | `.github/workflows/rust.yml`. |

## Historical and current findings

- Historical Cargo manifest/lock conflict markers are absent from current tracked files. Current source has no unmerged index entries or conflict markers. This does not make old commits clean.
- Historical CI startup failures were checked against GitHub annotations. The latest observed jobs were blocked before steps because the account had a billing lock. No hosted pass is claimed.
- Current SBOM omission was reproduced before regeneration and is fixed locally. The committed SBOM now matches `Cargo.lock` identities and SHA-256 checksums.
- The initial verification reported yanked `serde`, `serde_core`, and `serde_derive` `1.0.229` packages. Cargo updated the lockfile to `1.0.230`; the current locked dependency tree has no `1.0.229` reference, and the local inventory was regenerated. No blind lockfile rewrite was made.
- `lsp-server` `0.7.9` parsed untrusted `Content-Length` into an unchecked `Vec` resize. The production `mn-lsp` path no longer calls that stdio parser. The local cap is 8 MiB per frame, 8 KiB total headers, and 4 KiB per header line. This is an availability hardening measure, not a remote-code-execution claim.
- Signing and hosted provenance remain open. Existing signing script is not invoked by distribution workflow and no release key was used here.

## Validation

Executed with nightly toolchain, empty `RUSTC_WRAPPER`, and writable Cargo cache where needed:

- `cargo fmt --all -- --check`
- `cargo test -p mn-lsp --locked` -> 4 passed
- `cargo check -p mn-lsp --offline`
- `scripts/release/inventory.py` -> 28 registry hashes/licenses, 23 production packages, 39 notices
- `scripts/release/check_sbom.py` -> production identities and archive digests agree
- `scripts/verify.py` -> workspace build, tests, formatting, clippy, and all current `.mn` examples passed
- `scripts/verify_install.py` -> installed CLI checks and all current `.mn` examples passed
- `cargo tree --workspace --locked --offline` -> current locked dependency tree has no `serde 1.0.229` reference
- JSON parsing for generated release inventories passed
- `git diff --check` passed

Release audit tools, fuzzing, Miri, sanitizer, hosted CI, native OpenVINO SDK execution, signing/provenance, and multi-platform release qualification remain separate gates and must not be inferred from this report.

## Release recommendation

**HOLD** until dependency yanks are reviewed, hosted billing is fixed and workflows are rerun, release artifacts receive authorized signing/provenance, and required native/platform/leak evidence is collected.
