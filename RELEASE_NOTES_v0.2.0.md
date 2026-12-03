# v0.2.0 release notes · development draft

Candidate for testing is 0.2.0-dev.3. The release line adds resolved HIR, MIR and bytecode execution, followed by local module imports, scalar generic functions and nominal types, trait bounds, bounded iteration, integer collections, recoverable values and additional CPU tensor operations. The supplied English and Mongolian projects execute with either backend.

The default run command uses the reference interpreter. Use --backend vm for source execution on MNVM, build for a standalone verified image, and test for local project tests. Existing MNBC 1 images remain supported. MNBC 2 is required for newer data and operations.

The source archive includes all implementation files, Cargo locks, embedded standard modules, tests, examples and engineering reports. The prepared Linux x86-64 GNU binary package includes BUILD.json, SHA256SUMS, licenses and installation instructions. See INSTALLATION_GUIDE.md for both installation paths. V0.2.0_RELEASE_READINESS.md tracks the open public release gates.
