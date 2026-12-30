Multi-document stdio JSON-RPC. Supports initialization, shutdown, incremental/full
changes, diagnostics, same-document function definitions, completion, formatting,
hover (typed signatures from token scan), references, prepareRename/rename,
signatureHelp and semanticTokens/full (keyword/string/number/variable legend).
UTF-8 is selected if offered; otherwise UTF-16. UTF-16 positions use code-unit
counts; UTF-8 positions use byte offsets. Requests are synchronous.
Missing: workspace import overlays, cancellation and incremental compiler query
caching. Unknown methods return null. Stale document changes are ignored.
Verified by `scripts/c17_toolchain.py` and `scripts/phase22_protocol.py`.
