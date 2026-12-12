# Offline package driver

Use Python 3.11+ from repository root. Driver implements C16 bounded offline package workflow. Choose existing project using profile in PACKAGE_MANIFEST_SPEC.md.

Supported boundary:

- exact three-part versions only;
- local `path` dependencies and unpacked `registry/NAME/VERSION` entries;
- deterministic `mn.lock` generation and exact-byte verification;
- private staging tree for build/test;
- no network access, install scripts, archive publishing, signatures, yanking, or public registry.

Root package with `src/` must contain `src/main.mn`. Dependency package must contain `src/lib.mn`. Source trees are UTF-8 regular files without symlinks. Resolver limits are defined in DEPENDENCY_RESOLVER.md.

```sh
python3 scripts/mn_package.py lock ./app
python3 scripts/mn_package.py verify ./app
python3 scripts/mn_package.py build ./app --compiler /path/to/mn
python3 scripts/mn_package.py test ./app --compiler /path/to/mn
```

`build` writes `app/main.mnbc` after successful compilation. `test` executes existing compiler project test command. Compiler defaults to `mn` on PATH. Build/test subprocesses have 120-second timeout. Errors exit nonzero. Rust CLI retains own existing project behavior. Use driver for locked builds.

Run regression suite from repository root:

```sh
MN_TEST_COMPILER="$PWD/target/debug/mn" python3 -m unittest -v scripts/test_mn_package.py
```
