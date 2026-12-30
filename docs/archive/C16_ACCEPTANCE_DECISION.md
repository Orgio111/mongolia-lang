# C16 Acceptance Decision - Offline package and build ecosystem

**Decision:** `ACCEPTED FOR BOUNDED OFFLINE PACKAGE GRAPH AND LOCKED BUILD`
**Verification date:** 2026-12-13 UTC
**Source baseline:** `a057fb12205699fb16c5745101802997bd813e6f`
**Host:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Accepted

C16 accepts the existing Python package driver after targeted hardening:

- Exact-version local path and unpacked registry dependencies resolve offline.
- Dependency traversal and source staging are deterministic.
- `mn.lock` records exact package identity, location, dependencies, manifest hash, and source hashes.
- Lock, verify, build, and test use exact lock bytes.
- Root/source/tests symlinks and source-file symlinks are rejected.
- Root `src/` projects require `src/main.mn`; dependencies require `src/lib.mn`.
- Cycles, path traversal, module collisions, identity mismatches, invalid manifests, oversized graphs, invalid UTF-8, and post-lock tampering are rejected.
- Build/test compiler subprocesses have a bounded timeout.
- Package regression and fresh compiler integration pass.

## Not accepted

C16 does not qualify:

- Semantic-version ranges, feature selection, workspaces, editions, or conditional dependencies.
- Network registry access or archive import/extraction.
- Package publishing, namespace ownership, yanking, revocation, or advisories.
- Package signatures or hosted provenance.
- Sandboxed execution of package tests or compiler binaries.
- Separate compiled library artifacts or strict per-package import namespaces.

## Evidence

- `C16_BUILD_VERIFICATION.md`
- `verification/c16/C16_PACKAGE_CONFORMANCE.json`
- `PACKAGE_MANIFEST_SPEC.md`
- `LOCKFILE_SPEC.md`
- `DEPENDENCY_RESOLVER.md`
- `PACKAGE_SECURITY_MODEL.md`
- `scripts/mn_package.py`
- `scripts/test_mn_package.py`

## Release decision

C16 is a development-phase acceptance only. Keep:

```text
RELEASE GATE: HOLD
```
