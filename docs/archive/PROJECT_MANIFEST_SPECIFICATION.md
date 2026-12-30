# Local project selection
A project directory contains a regular mn.toml file. The development CLI uses its presence to select project mode. The existing scaffold writes [package], name and version. File contents do not select a compiler edition, authorize external dependencies or affect resolution in this version.

For run, compile, build and check, prefer src/main.mn and then main.mn. check also accepts a library project with src/lib.mn. Library checking uses a compiler-owned empty entry when needed to validate every declaration through the shared whole-program checker. Run a library through a separately compiled consumer. Imported .mn files are local source dependencies. Reusable library binary artifacts and manifest dependency resolution remain open.

mn test DIRECTORY discovers regular tests/*.mn, sorts by path and runs each with MNVM. Module paths are rooted in the project's src directory when it exists, otherwise in the project directory. Each test is a standalone program; use std::core::assert for predicates. A test error stops the suite. The limit is 256 test files. examples/ and docs/ are optional. mn init preserves its previous main.mn layout.
