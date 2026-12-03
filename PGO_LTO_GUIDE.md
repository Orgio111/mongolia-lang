# Training profiles, link-time optimization and private object reuse

Run from the source root with the Rust toolchain on PATH, a release mn built with the mlir feature, and LLVM 19.1.7 tools. Point the final optional argument at a matching clang with access to its resource headers and LLD.

```sh
python3 benchmarks/phase18_link.py target/release/mn "$MN_MLIR_TOOLS" --thin-cc "$MN_MLIR_TOOLS/clang"
python3 benchmarks/phase18_build_profile.py target/release/mn "$MN_MLIR_TOOLS"
```

The first command builds real standalone Mongolia executables through MN_NATIVE_CC. It compares ordinary linking, GCC instrumented code generation and profile use, GCC full LTO with the BFD linker plugin, and optional Clang ThinLTO. The native bridge is the optimization unit. The Rust launcher and LLVM-generated object enter the link as machine code. This is not whole-program cross-language PGO/LTO. Each build and training run must produce the MNVM result. A held-out rectangular matmul tests consumption independently of the training shape.

GCC generates coverage counters for the C bridge and the training application writes one gcda file into a new private directory. The script removes the per-build temporary prefix from the GCC profile name. Consumption promotes missing and mismatched profile warnings to errors. A negative control points at an empty directory and requires an error and no published ELF. Source, flags, compiler and target stay fixed for the experiment. Profiles expire when the temporary directory closes. Do not carry them between builds of different sources, compiler versions, target options or ABI versions.

The second command instruments subprocess wall time and tests process-private reuse of exactly one C object. The directory is unique per run, the compiler installation, ABI, environment and host are held fixed, and the content key includes the bridge bytes, command arguments and compiler path. Reuse must yield byte-identical linked programs and identical numeric output. A persistent or shared cache would also need immutable toolchain, header, CPU target, flag, runtime ABI and environment identities plus ownership and atomic publication controls. The installed compiler creates fresh objects. Neither cache experiment nor a training profile is required to build or run production code.
