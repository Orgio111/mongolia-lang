# Phase 22 development checkpoint

Parent b7e6cbdc0fe2c109e8f68d68f20d8b025f0559cb. Added mn-lsp, mn-debug,
a Neovim adapter and a stdio regression harness. The compiler performs diagnostics
without running the document. Formatting and navigation cover a limited single-file subset.
Qualification remains partial pending multi-file overlays, richer semantic operations,
cancellation, hostile-input limits and a live editor session.
