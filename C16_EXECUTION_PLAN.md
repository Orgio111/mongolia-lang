# C16 Execution Plan - Offline package and build ecosystem

**Phase:** C16
**Date:** 2026-12-13
**Repository:** `Orgio111/mongolia-lang`
**Baseline:** `a057fb12205699fb16c5745101802997bd813e6f`
**Release gate:** `HOLD`

## Objective

Qualify and harden the implemented offline package/build prototype without claiming a public registry, network installation, signatures, or publishing.

## Accepted scope

- UTF-8 `mn.toml` manifest parsing.
- Exact three-component versions.
- Local `path` dependencies.
- Unpacked local `registry/NAME/VERSION` dependencies.
- Deterministic dependency traversal and source staging.
- `mn.lock` generation and full-byte verification.
- Manifest/source SHA-256 integrity records.
- Private temporary build/test staging.
- Bounded compiler subprocess timeout.
- No-script manifest policy.
- Symlink, traversal, collision, cycle, identity, source-limit, and tamper rejection.

## Deferred scope

- Semantic-version ranges and feature resolution.
- Workspace manifests and conditional dependencies.
- Network access, archive import/extraction, authenticated indexes.
- Public registry, publishing, namespace ownership, yanking, key revocation.
- Package signatures and hosted provenance.
- Sandboxing untrusted package tests or compiler binaries.
- Per-package import namespaces and separate compiled library artifacts.

## Changes

- Harden `scripts/mn_package.py` root/source validation.
- Make source enumeration and staged bytes deterministic.
- Require `src/main.mn` for root `src/` projects.
- Reject root and tests directory symlinks.
- Bound package compiler subprocesses to 120 seconds.
- Make package regression tests runnable from repository root.
- Run package integration from `scripts/verify.py` with the built compiler.
- Update package specifications and status evidence.

## Acceptance gates

1. Package resolver regression suite passes, including compiler integration.
2. Fresh offline graph passes lock, verify, build, bytecode verify/exec, and test.
3. Tampered sources and unsafe graph inputs fail closed.
4. Workspace build/test/fmt/clippy remain passing on a clean source baseline.
5. Unsupported registry/release features remain explicitly unqualified.
6. Release gate remains `RELEASE GATE: HOLD`.

Machine-readable evidence: `verification/c16/C16_PACKAGE_CONFORMANCE.json`.
