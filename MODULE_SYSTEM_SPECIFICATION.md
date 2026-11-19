# Local modules
A root source file may import root-relative identifier paths such as util::math. The corresponding file is util/math.mn under the root source directory. Bind its final component or an explicit alias using as. An optional module declaration must match the import path. Each file has its own function namespace. An imported function must be marked pub and called through the import alias. Imports are private by default. Declaration and import order within their respective sections is deterministic. Cycles, duplicate aliases and unknown or private functions are errors.

The loader bounds file count, total source bytes and nesting, requires regular files and rejects symlink components in imported paths. The project directory must remain stable during compilation. Diagnostics map a combined byte offset back to the original source file. Registry dependencies require further design.

A pub import explicitly re-exports its alias. Qualified resolution traverses each exported edge; any private intermediate alias makes the access invalid. The rule also applies to qualified type names. A public function signature must not expose a private nominal type.
