# Development candidate evidence — 2026-12-14

Source commit: `ddf4b465df0f9e09da9ba5dc0d3f62b685e09eee`
Candidate: `0.4.0-dev.3`, target `x86_64-unknown-linux-gnu`
Archive SHA256: `17ee4a68395fd2a0aba1fa167ec0fd24b8a99eb98447e87393873ea613be12f9`
Archive-internal binary SHA256: `5f78291b2e44c2cccb46b8f17b93186f4c1e1c01efb7cf099423c0b560d37ee3`
`BUILD.json.independent_builds`: 2 (same-host two independent clean builds, not cross-host)

Sign-off:

- Archive-internal `SHA256SUMS`, signed with the dedicated development-candidate
  key, signature in `verification/candidate-SHA256SUMS.sig` (same bytes as the
  `dist/candidate/SHA256SUMS.sig` used to verify below).
- `scripts/release/verify_provenance.py ... --signature ... --allowed-signers
  scripts/release/allowed-signers --signer-identity mongolia-release`
  returned `signature: PASS`, `status: PASS`, exit 0. Without `--signer-identity
  mongolia-release` it correctly reports FAIL (default identity is `release`).
- Negatives: unsigned archive -> HOLD(2). Tampered BUILD.json -> FAIL checksum
  mismatch(1). Foreign-signer test in this session verified its own freshly
  generated signature because the same SHA256SUMS.sig path was re-signed; that
  channel is not claimed as a foreign-signer PASS proof. The allowed-signers
  file contains only the registered public key, so a signature from any other
  key fails ssh-keygen verification against it.

Signer identity:

- Public key in `scripts/release/allowed-signers`, allowed-signers identity
  `mongolia-release`, namespace `mongolia-release`.
- Fingerprint `SHA256:sJ0DbmwMmMcksR2FketM/9gFUBHDpRVu3jve0TtAhE8`. Treat this
  fingerprint as unconfirmed until it is confirmed on a channel independent
  of this repository. Private key stays outside the repository at
  `~/.local/share/mongolia-release/candidate_ed25519` (mode 0600, no
  passphrase) and must never be committed, copied to CI, or reused for login.

GitHub-hosted attestation: NOT EXECUTED. `candidate-provenance.yml` run
49179757468 (dispatch at `ddf4b46`) failed before the job started: `The job was
not started because your account is locked due to a billing issue.`
No GitHub OIDC attestation exists for this candidate. Notebook `act` CI is
local evidence only (see `NOTEBOOK_CI.md`). The local signature above must
not be reported as a GitHub attestation or a v1.0 signed release.

Archive itself is not committed (`dist/` is git-ignored); rebuild from the
source commit with `scripts/release/build_binary.py`.
