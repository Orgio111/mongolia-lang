# Notebook CI (local, no GitHub billing)

GitHub-hosted runs on this account currently fail before starting with
`The job was not started because your account is locked due to a billing issue.`
(verified from check-run annotations, e.g. run 49124107456, 2026-12-13).
The repository Actions setting is enabled; the lock is account-level and
cannot be changed from this repository.

Local alternative: `act` 0.2.99 with the self-hosted executor runs the same
workflow files on this notebook without any GitHub runner, token, or charge:

```sh
mkdir -p ~/mn-notebook-ci/work ~/mn-notebook-ci/cargo-home ~/mn-notebook-ci/home
git archive HEAD | tar -x -C ~/mn-notebook-ci/work
# seed an isolated CARGO_HOME registry cache from ~/.cargo (read-only copy),
# then run with an isolated HOME and no secret/env files:
CARGO_HOME=$HOME/mn-notebook-ci/cargo-home RUSTC_WRAPPER= CARGO_ENCODED_RUSTFLAGS= \
HOME=$HOME/mn-notebook-ci/home \
PATH=$HOME/.rustup/toolchains/1.100.0-x86_64-unknown-linux-gnu/bin:$PATH \
act -W ~/mn-notebook-ci/work/.github/workflows/rust.yml -j build \
  -P ubuntu-latest=-self-hosted --container-daemon-socket - \
  --secret-file /dev/null --env-file /dev/null --var-file /dev/null --input-file /dev/null \
  -C ~/mn-notebook-ci/work
```

Verified 2026-12-14 on `main` @ `c686434` plus the candidate workflow and
distributed OpenVINO files: `Rust/build` job succeeded (workspace build and
full test suite, 0 failures). The executor used the host's Rust 1.100.0
toolchain and the copied source tree; no credentials, wallet, or home
directory contents were exposed (all `act` file inputs pointed at
`/dev/null`, and `HOME`/`CARGO_HOME` were isolated directories).

This is notebook evidence only. It is not a GitHub-hosted run, produces no
GitHub check, attestation, or OIDC identity, and must not be reported as
hosted CI PASS. The manual `candidate-provenance.yml` workflow still requires
GitHub-hosted execution and remains BLOCKED by the billing lock until the
account lock is resolved.
