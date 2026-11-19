# CLI in 0.2.0-dev.2

| Command | Behavior |
|---|---|
|mn check FILE|Whole-module static validation.|
|mn run FILE [--backend interpreter]|Validated AST execution.|
|mn run FILE --backend vm [--no-opt]|Compile to verified instructions and execute.|
|mn compile FILE [--no-opt]|Create sibling .mnbc. Refuses overwrite.|
|mn verify FILE.mnbc|Silent success after validation.|
|mn disasm FILE.mnbc|Validated constants, functions, blocks, opcodes and byte spans.|
|mn exec FILE.mnbc|Execute a verified file without source.|
|mn init [DIRECTORY]|Create legacy project scaffold.|
|mn --help, mn --version|Usage and version.|

--lang en or --lang mn selects diagnostics. Exit 0 means success, 1 a source/artifact/runtime error and 2 argument or file I/O failure.
