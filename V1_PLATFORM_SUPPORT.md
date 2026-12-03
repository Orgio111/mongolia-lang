# Installation qualification

| Platform | Current evidence | Release status |
|---|---|---|
| Linux x86-64 | Earlier binary exercised locally; current source package available | Clean install and current binary pending |
| Linux AArch64 | Native distribution workflow configured | NOT EXECUTED for this revision |
| Windows x86-64 | Native distribution workflow configured | NOT EXECUTED for this revision |
| macOS x86-64 and AArch64 | Two native workflow targets configured | NOT EXECUTED for this revision |

On each proposed native platform, build from a clean checkout, install into a temporary prefix, run scripts/verify_install.py and execute the English and Mongolian matmul tutorials. Record native target triple, host version, binary hash and output. Verify uninstall leaves unrelated files intact. docs/USER_GUIDE.md and docs/GETTING_STARTED_MN.md contain the existing tutorials.
