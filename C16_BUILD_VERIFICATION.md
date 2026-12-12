# C16 Build Verification - Offline package and build ecosystem

**Verification date:** 2026-12-13 UTC
**Repository:** `Orgio111/mongolia-lang`
**Baseline:** `a057fb12205699fb16c5745101802997bd813e6f`
**Host:** Linux `x86_64-unknown-linux-gnu`
**Toolchain:** Rust `1.100.0`, Cargo `1.100.0`, Python `3.14`
**Release gate:** `HOLD`

## Package implementation evidence

| Check | Result | Evidence boundary |
|---|---|---|
| Resolver regression suite | `PASS` | 11 tests; cycle, identity, path traversal, module collision, source ordering, missing root entry, symlinked source/tests directories, symlinked source file, tamper |
| Compiler package integration | `PASS` | 11/11 tests with `MN_TEST_COMPILER=target/debug/mn`; package lock/build twice/verify/exec/test |
| Fresh offline package | `PASS` | Temporary root plus local registry dependency; lock, verify, build, bytecode verify/exec, and test returned expected output |
| Python syntax/help | `PASS` | `python3 -m py_compile scripts/mn_package.py scripts/test_mn_package.py`; driver help |
| Lock reproducibility | `PASS` | Repeated lock generated identical bytes |
| Source staging order | `PASS` | Lexical file order and sorted returned staging map |
| Root entry validation | `PASS` | `src/` without `src/main.mn` rejected |
| Symlink policy | `PASS` | Root/source/tests/dependency source symlink fixtures rejected |
| Subprocess bound | `IMPLEMENTED` | Build/test compiler subprocess timeout set to 120 seconds; timeout error exits nonzero |

## Commands

```text
python3 -m unittest -v scripts/test_mn_package.py
MN_TEST_COMPILER="$PWD/target/debug/mn" python3 -m unittest -v scripts/test_mn_package.py
python3 -m py_compile scripts/mn_package.py scripts/test_mn_package.py
python3 scripts/mn_package.py --help
```

The compiler integration command produced:

```text
Ran 11 tests in 0.596s
OK
```

The standalone suite without `MN_TEST_COMPILER` correctly reports one skipped integration test. The verification pipeline now supplies the built compiler so package integration is not skipped in normal repository verification.

## Security boundary

The driver remains offline and no-script-by-default. It rejects path traversal, symlinked package/source paths, source collisions, dependency cycles, identity mismatches, invalid names/versions, oversized manifests/source graphs, invalid UTF-8, and lock tampering. It stages validated bytes in a private temporary directory before invoking the compiler.

This does not authenticate package authors, sandbox compiler/test execution, verify package signatures, import archives, access a network registry, publish packages, implement yanking, or provide hosted provenance.

## Repository-wide status

C16 package checks passed on the current working tree. Full workspace verification must be interpreted against any unrelated user-owned Rust changes present in the working tree. Existing user edits currently produce a dead-code warning and formatting/clippy failures in `crates/mn-core`; those changes were not made by C16 and were not modified.

## Decision

C16 package/build prototype is accepted for its bounded offline scope. Public package ecosystem and release qualification remain incomplete:

```text
RELEASE GATE: HOLD
```

Machine-readable record: `verification/c16/C16_PACKAGE_CONFORMANCE.json`.
