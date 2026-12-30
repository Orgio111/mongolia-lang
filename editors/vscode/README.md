# Mongolia Language Extension for VS Code

Provides bilingual (Mongolian Cyrillic and English) syntax highlighting, LSP language intelligence, and DAP debugging for `.mn` source files.

## Features

- Complete TextMate grammar (`syntaxes/mongolia.tmLanguage.json`) covering EN and MN Cyrillic keywords, types (`Tensor`/`Тензор`, `BitSlice`/`БитЗүсмэл`, `Channel`/`Суваг`, `SIMD`/`СИМД`), hex/binary literals (`0x...`, `0b...`), pipe (`|>`), bit patterns (`<<...>>`), and attributes (`@tile`, `@grad`, `@stack`, `@freeze`).
- Language Server Protocol integration via `mn lsp` (multi-file workspace indexing, cross-file go-to-definition, hover types/shapes, bilingual completion, live diagnostics).
- Debug Adapter Protocol integration via `mn debug --dap`.

## Configuration

Set `mongolia.compilerPath` in VS Code settings if `mn` is not on your `PATH`.
