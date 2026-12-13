# C17 Acceptance Decision - Developer toolchain

**Decision:** `ACCEPTED FOR BOUNDED TOOLCHAIN (LSP + fmt + REPL + debugger)`
**Verification date:** 2026-12-13 UTC
**Host:** Linux `x86_64-unknown-linux-gnu`
**Release gate:** `HOLD`

## Accepted

- LSP (`crates/mn-lsp`): multi-document state, hover with typed signatures, references, prepareRename/rename, signatureHelp, semanticTokens/full, definition, completion, formatting; UTF-8/UTF-16 negotiated positions.
- Formatter: `mn fmt FILE [--check]` collapses multi-space gaps between lexer tokens; comments/literals/keyword spelling preserved; malformed source rejected without edit.
- REPL: `mn repl` accumulates function/data definitions; bare expressions print; `.quit` exits.
- Debugger (`mn-debug`): step (`s`), continue (`c`), breakpoint (`b LINE`), locals inspection (`v`) via `execute_traced_locals`.

## Not accepted

- Multi-file workspace overlays/import resolution in LSP (single-buffer + multi-doc only).
- DAP integration, native debug info, conditional breakpoints.
- Formatter AST pretty-printing (token-gap normalization only, per `FORMATTER_SPEC.md`).

## Evidence

- `scripts/c17_toolchain.py` → `verification/c17/C17_TOOLCHAIN_CONFORMANCE.json` (PASS, both encodings)
- `scripts/phase22_protocol.py` regression still required before release.
