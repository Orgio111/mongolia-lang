# Package trust boundary

Use a trusted compiler binary, reviewed lockfile and a local directory whose paths cannot be modified concurrently by an untrusted process. Dependency path segments exclude separators within names, absolute roots and dot segments. The driver checks dependency directories and source files for symlinks, enforces input limits, and retains verified bytes for compilation in a private temporary tree. Tests execute Mongolia code using the supplied compiler. The manifest accepts no scripts or shell commands.

The lock detects input changes after review. It offers no authentication of a package author. Concurrent hostile filesystem modification, hostile compiler executables, sandboxing of test programs and public registry operation remain outside this profile.
