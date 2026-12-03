Single-buffer stdio JSON-RPC. Supports initialization, shutdown, incremental/full
changes, diagnostics, same-document function call definitions, function-name
completion and formatting. UTF-8 is selected if offered; otherwise UTF-16.
Compiler parsing and checking use the exact submitted buffer. Requests are synchronous.
Missing: workspace import overlays, semantic hover, references, rename, cancellation
and incremental compiler query caching. Stale document changes are ignored.
