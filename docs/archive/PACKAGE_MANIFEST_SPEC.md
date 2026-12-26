# Offline package profile 1

The C16 Python driver reads UTF-8 TOML. A root binary supplies `src/main.mn` and optional `tests/*.mn`; legacy root `main.mn` is accepted when `src/` is absent. Each dependency exports one `src/lib.mn` module under its package name. Names match `[a-z][a-z0-9_]{0,62}`, excluding `std`. Versions contain three unsigned decimal components without leading zeroes.

```toml
[package]
name = "app"
version = "1.0.0"
[dependencies]
algebra = { version = "1.2.0", path = "vendor/algebra" }
metrics = { version = "0.2.1" }
```

Paths are relative to root project even inside transitive manifests. Unsupported keys are errors. Root and dependency source directories cannot be symlinks, and all `.mn` inputs must be regular UTF-8 files. Source enumeration and staged input order are lexical and deterministic. Ranges, prereleases, editions, workspaces, features and conditional dependencies require a future format.
