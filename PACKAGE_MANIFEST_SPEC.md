# Offline package profile 1

The Phase 23 Python driver reads UTF-8 TOML. A root binary supplies src/main.mn (or main.mn) and optional tests/*.mn. Each dependency exports one src/lib.mn module under its package name. Names match [a-z][a-z0-9_]{0,62}, excluding std. Versions contain three unsigned decimal components without leading zeroes.

```toml
[package]
name = "app"
version = "1.0.0"
[dependencies]
algebra = { version = "1.2.0", path = "vendor/algebra" }
metrics = { version = "0.2.1" }
```

Paths are relative to the root project even inside transitive manifests. Unsupported keys are errors. Ranges, prereleases, editions, workspaces, features and conditional dependencies require a future format.
