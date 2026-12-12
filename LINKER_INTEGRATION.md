# Building a Mongolia CPU executable

Use a Linux x86-64 GNU development host with the pinned Rust toolchain (1.100.0), working C compiler and linker, GNU binutils, glibc development files and Debian LLVM/MLIR 19.1.7. The Debian packages for this toolchain are mlir-19-tools and llvm-19. verification/phase17/toolchain.txt records the binaries measured locally. Use a trusted tool directory and writable project directory.

From the repository root:

```sh
cargo install --locked --path crates/mn-cli --features mlir --root "$PWD/target/native-install"
export MN_MLIR_TOOLS=/usr/lib/llvm-19/bin
cp examples/matmul.mn target/native-install/matrix.mn
target/native-install/bin/mn build target/native-install/matrix.mn --target cpu --profile release
target/native-install/matrix.native
```

Expected stdout is `[[19.0, 22.0], [43.0, 50.0]]`. The executable can be copied to another path on the tested host and run without the compiler or source. It links the small C adapter, generated code and Rust formatting runtime into one ELF. Platform libraries are dynamically resolved. See verification/phase17/elf.txt for inspected dependencies.

The default build emits .mnbc. Native builds accept debug (O0), release (O2), or an explicit --opt-level 0 through 3. The selected level applies to LLVM, the C bridge and the Rust launcher. All use strict numerical semantics by default and retain line tables. The GNU compiler runtime supplies the CPU feature table; fused matmul also links the platform math library. Debugging support covers source locations for generated functions and instructions; generated wrapper and runtime instructions have separate locations. Local variable inspection, stack traces and source-level stepping across every optimized expression remain open.

The driver creates a mode-0700 sibling staging directory, writes compiler-generated input, runs each tool without a shell and checks its exit status, then hard-links the fully linked output into place. A collision fails without overwriting the destination. The staging directory is removed on ordinary success and error. Abrupt process termination can leave that directory behind. The target directory must support hard links. MN_NATIVE_CC selects a trusted C compiler/linker driver (absolute path or PATH name). MN_MLIR_TOOLS selects mlir-translate, opt and llc together, and supplies mlir-opt unless MN_MLIR_OPT is set. MN_MLIR_OPT selects the native build's mlir-opt executable and takes precedence over MN_MLIR_TOOLS for that one tool. If unset, suffixed tool names such as llc-19 are resolved from PATH. Only the host tools are selectable; Mongolia source cannot introduce linker flags or libraries.
