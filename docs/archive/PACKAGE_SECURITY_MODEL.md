# Package trust boundary

Use a trusted compiler binary, reviewed lockfile and a local directory whose paths cannot be modified concurrently by an untrusted process. Dependency path segments exclude separators within names, absolute roots and dot segments. The C16 driver checks root/dependency directories and source files for symlinks, enforces input limits, enumerates/stages verified bytes deterministically in a private temporary tree, and bounds compiler subprocesses to 120 seconds. Tests execute Mongolia code using supplied compiler. Manifest accepts no scripts or shell commands.

The lock detects input changes after review. It offers no authentication of package author and is not a signature. Concurrent hostile filesystem modification after validation, hostile compiler executables, sandboxing of test programs, archive extraction, network registry operation, publishing, yanking, and public provenance remain outside this profile.
