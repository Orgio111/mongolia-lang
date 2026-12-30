# Installation qualification

> This matrix records release qualification boundaries. The current Linux x86-64 local source/CLI checks pass as documented in [`CURRENT_STATUS.md`](CURRENT_STATUS.md); the other runtime rows remain unexecuted unless explicitly evidenced below.

| Platform | Current evidence | Release status |
|---|---|---|
| Linux x86-64 | Current `0.4.0-dev.3` source and installed CLI checks pass locally on the observed host | PASS, local bounded scope |
| Linux AArch64 | Native distribution workflow configured | NOT EXECUTED for this revision |
| Windows x86-64 | Native distribution workflow configured | NOT EXECUTED for this revision |
| macOS x86-64 and AArch64 | Two native workflow targets configured | NOT EXECUTED for this revision |

On each proposed native platform, build from a clean checkout, install into a temporary prefix, run scripts/verify_install.py and execute the English and Mongolian matmul tutorials. Record native target triple, host version, binary hash and output. Verify uninstall leaves unrelated files intact. docs/USER_GUIDE.md and docs/GETTING_STARTED_MN.md contain the existing tutorials.
