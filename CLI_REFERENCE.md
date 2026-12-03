# CLI · 0.4.0-dev.3

Feature build on Linux x86-64 GNU: `mn build FILE_OR_DIRECTORY --target cpu [--profile debug|release | --opt-level 0|1|2|3] [--fast-math contract-matmul] [--lang en|mn]` creates a new sibling file with extension .native and produces no stdout on success. The default profile is release (O2); debug maps to O0. An explicit level replaces the profile selector. The optional contraction flag applies only to matrix accumulation. See CPU_OPTIMIZATION_SPECIFICATION.md. A source legality error exits 1 and a tool, linking or publication failure exits 2. See LINKER_INTEGRATION.md.

| Command | Behavior |
|---|---|
| mn check FILE_OR_DIRECTORY | Resolve the whole project and validate types, shapes and bodies. Accepts a library-only project directory. |
| mn run FILE_OR_DIRECTORY | Execute on the reference interpreter. Select --backend vm for MNVM; VM accepts --no-opt. |
| mn compile FILE_OR_DIRECTORY, mn build FILE_OR_DIRECTORY | Exclusively create entry.mnbc next to the source entry, with the actual file stem. Both accept --no-opt. Output is verified bytecode. |
| mn verify FILE.mnbc | Validate a complete MNBC 1, 2 or 3 image. Silent success. |
| mn exec FILE.mnbc, mn disasm FILE.mnbc | Execute or inspect a verified standalone file. |
| mn test DIRECTORY | Run each tests/*.mn program on MNVM in lexical filename order. |
| mn init [DIRECTORY] | Create mn.toml and main.mn with no overwrite. |
| mn --help, mn --version | Print usage or Cargo package version. |

Pass --lang en or --lang mn for the diagnostic catalog. An imported-source error identifies the module file and its local location. Exit 0 means success, 1 indicates source, resolver, bytecode, assertion or runtime failure, and 2 indicates usage or host I/O failure. A missing imported module is a resolver diagnostic. Each successful run flushes buffered output. A test suite can have earlier successful test output before a later test fails.

The optional mn-train executable exposes train, resume, eval and inspect. TRAINING_RUNTIME.md defines options, exit codes and model selection. Install it from the source workspace using INSTALLATION_GUIDE.md.

With the mlir Cargo feature, `mn emit-mlir FILE_OR_DIRECTORY [--lang en|mn]` writes verified high-level IR to stdout. Unsupported source or MIR and failed verification exit 1. A missing or incompatible verifier exits 2. Point MN_MLIR_OPT at mlir-opt 19.1.7. See MLIR_TOOLCHAIN_MATRIX.md.
