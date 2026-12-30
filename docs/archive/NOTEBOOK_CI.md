# Notebook CI (local, no GitHub billing)

GitHub-hosted runs on this account currently fail before starting with
`The job was not started because your account is locked due to a billing issue.`
(verified from check-run annotations, e.g. run 49179963694 / check-run
151290238998 at commit `3dbfea7`, 2026-12-13). The repository Actions setting
is enabled (`allowed_actions: all`, `sha_pinning_required: false`); the lock
is account-level and cannot be changed from this repository.

Local alternative: `act` 0.2.99 with the self-hosted executor runs the same
workflow files on this notebook without any GitHub runner, token, or charge:

```sh
rm -rf ~/mn-act-work && mkdir -p ~/mn-act-work/cargo-home
cp -a ~/.cargo/registry/cache ~/mn-act-work/cargo-home/registry/
cp -a ~/.cargo/registry/index ~/mn-act-work/cargo-home/registry/
mkdir -p ~/mn-act-home
CARGO_HOME=$HOME/mn-act-work/cargo-home RUSTC_WRAPPER= CARGO_ENCODED_RUSTFLAGS= \
PATH=$HOME/.rustup/toolchains/1.100.0-x86_64-unknown-linux-gnu/bin:$PATH \
HOME=$HOME/mn-act-home \
act -W .github/workflows/candidate-provenance.yml -j candidate \
  -P ubuntu-24.04=-self-hosted --container-daemon-socket - \
  --secret-file /dev/null --env-file /dev/null --var-file /dev/null --input-file /dev/null \
  -C /home/arajim/Documents/mongolia-lang
```

Verified 2026-12-14 on `main` @ `3dbfea7`:
- `actions/checkout` pinned to `11d5960a326750d5838078e36cf38b85af677262`, `persist-credentials: false`.
- `cargo fetch --locked`, two clean independent release builds via
  `scripts/release/build_binary.py x86_64-unknown-linux-gnu dist`.
- `scripts/release/verify_binary.py dist/mn-0.4.0-dev.3-x86_64-unknown-linux-gnu.zip`
  passed: archive checksums, installer, examples, exit statuses all OK.
- Source identity check: `mn-0.4.0-dev.3-x86_64-unknown-linux-gnu.zip: OK`,
  `BUILD.json: OK`, source commit matched `EXPECTED_SHA`.
- `actions/attest-build-provenance@977bb373ede98d70efdf65b84cb5f73e068dcc2a`
  could not complete on the notebook: GitHub OIDC ID token is unavailable
  outside GitHub-hosted runners (`Unable to get ACTIONS_ID_TOKEN_REQUEST_URL`).
  That step requires hosted CI, which remains billing-blocked; the local
  signature evidence stands on its own (see `verification/candidate-2026-12-14.md`).

This is notebook evidence only. It is not a GitHub-hosted run, produces no
GitHub check, attestation, or OIDC identity, and must not be reported as
hosted CI PASS. No credentials, wallet, or home directory contents were exposed
(all `act` file inputs pointed at `/dev/null`, and `HOME`/`CARGO_HOME` were
isolated directories). `~/.cargo/config.toml` was not modified.
