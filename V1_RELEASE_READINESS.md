# v1.0 qualification decision — HOLD

The workspace identifies itself as 0.4.0-dev.3. A v1.0 release candidate cannot be cut from the available evidence.

| Gate | Observation | Evidence required to close |
|---|---|---|
| Compiler identity and build | Workspace is 0.4.0-dev.3. Pinned Rust 1.100.0/Cargo are available locally; pinned debug/release builds, tests, format and Clippy pass. | Build this exact source twice on clean hosts, record commit and binary digests, then rerun conformance and verify_install.py. |
| Components and licenses | Historical Phase 25 evidence recorded 16 missing SPDX identities. Current remediation regenerated the SBOM/inventory and root/fuzz `cargo-audit 0.22.1` scans pass; release review remains open. | Review current advisories and notices, then attach `check_sbom.py` output, lockfile audits, signatures, and provenance to the exact candidate. |
| Phase prerequisites | Physical GPU lifecycle, portable device coverage, tooling, locked package integration and trained-model qualification remain open. | Close the earlier readiness reports or approve and document a smaller stable product scope through governance. |
| Platform, security and release | Native installation evidence for this revision, fuzz/sanitizer transcripts, independent review and release signing are outstanding. | Attach native runner logs, vulnerability disposition, SBOM and signatures to one immutable candidate manifest. |
| Compatibility | Candidate boundaries remain proposals. | Approve vocabulary, bytecode reader policy and API fixtures against the exact candidate. |

Release engineering may stage an internal candidate only after the blockers close. Run an independent clean installation and digest check before rollout. The maintainer must authorize public distribution separately. If verification fails, quarantine the candidate and keep users on the last independently approved version. If already distributed, preserve historical artifacts and issue a new version and advisory.
