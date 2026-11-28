# Experimental local driver

Use Python 3.11+ from the repository root. Choose an existing project using the profile in PACKAGE_MANIFEST_SPEC.md.

```sh
python3 scripts/mn_package.py lock ./app
python3 scripts/mn_package.py verify ./app
python3 scripts/mn_package.py build ./app --compiler /path/to/mn
python3 scripts/mn_package.py test ./app --compiler /path/to/mn
```

Build writes app/main.mnbc after successful compilation. Test executes the existing compiler's project test command. The compiler defaults to mn on PATH. Errors exit nonzero. The Rust CLI retains its own existing project behavior. Use the package driver for locked builds.
