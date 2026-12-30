# C12 Build Verification - Bounded Automatic Differentiation

**Verification date:** 2026-12-13 UTC
**Repository:** `Orgio111/mongolia-lang`
**Branch:** `security-remediation-20261209`
**Source baseline before evidence commit:** `f56a232e7937da1f4a8b339bdb9644f25e0849ef`
**Target:** Linux `x86_64-unknown-linux-gnu`
**Toolchain:** Rust `1.100.0` from `rust-toolchain.toml`
**Cargo environment:** `HOME=/home/arajim`, `CARGO_HOME=/tmp/mn-cargo`, `CARGO_TARGET_DIR=/tmp/mn-target-c12`, empty `RUSTFLAGS` and `RUSTC_WRAPPER`
**Release gate:** `HOLD`

C12 qualifies the existing first-order automatic-differentiation subset. It does not claim general automatic differentiation or a v1.0 release.

## Commands and results

| Command | Result | Evidence |
|---|---|---|
| `cargo test --locked -p mn-core --test c12 -- --nocapture` | `PASS` | 6 focused tests passed, 0 failed. |
| `cargo test --workspace --locked` | `PASS` | Debug workspace tests and doc tests completed without failures. |
| `cargo test --workspace --release --locked` | `PASS` | Release workspace tests completed without failures. |
| `cargo fmt --all -- --check` | `PASS` | No formatting changes required. |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | `PASS` | No warnings. |
| `cargo build --locked -p mn-cli` | `PASS` | Debug CLI build completed. |
| `cargo build --locked --release -p mn-cli` | `PASS` | Release CLI build completed. |
| `python3 scripts/phase14_gradients.py /tmp/mn-target-c12/release/mn` | `PASS` | 24 scalar and 6 tensor coordinates; maximum centered-difference error scalar `3.18739e-09`, tensor `2.00775e-10`. |
| `python3 scripts/phase14_benchmark.py /tmp/mn-target-c11 /tmp/mn-target-c12 --rounds 2` | `PASS` | 12 workloads, two executable lanes, two rounds; output parsed as JSON. |
| `python3 scripts/verify.py` | `PASS` | Existing examples and repository checks passed. |
| `python3 scripts/verify_install.py` | `PASS` | Install/version/init/check/run smoke passed. |
| `python3 -m compileall -q scripts benchmarks` | `PASS` | Verification scripts compile. |
| `python3 -m json.tool COMPILER_FEATURE_REGISTRY.json` | `PASS` | Registry JSON valid after the C12 metadata update. |
| `git diff --check` | `PASS` | No whitespace errors. |

## Focused C12 regression coverage

`crates/mn-core/tests/c12.rs` covers:

- Scalar `grad`, `jvp`, and `vjp` across reference, optimized MNVM, unoptimized MNVM, and MNBC round trips.
- English/Mongolian AD alias parity.
- Static rank-2 tensor `grad`, `jvp`, and `vjp` shape/value parity.
- Repeated graph edges and disconnected inputs.
- Rejection of discrete targets, tensor-output `grad`, recursion, effects, invalid seeds, and expansion over-budget.

## Benchmark repair

`scripts/phase14_benchmark.py` previously assumed an un-hashed `release/libmn_core.rlib`. Cargo emitted the release library under a hashed build output directory in this workspace. The script now accepts the canonical artifact when present, otherwise requires exactly one `libmn_core-*.rlib` under the target release tree and fails closed for missing or ambiguous artifacts.

The benchmark result is a local measurement, not a claim that C12 improved Phase 13 performance. It uses existing C11 and C12 target trees only to exercise the tool and artifact path.

## Supported scope confirmed

The evidence confirms first-order pure unary scalar/static rank-2 `f64` AD with analytical, finite-difference, duality, bilingual, backend, image, and rejection checks. The compiler continues to reject unsupported AD rather than silently producing a derivative.

## Not claimed

- Higher-order, nested, control-flow, effect-aware, mutation-aware, or multi-parameter AD.
- Dynamic/N-dimensional tensors, views, strides, broadcasting, device or GPU/NPU AD.
- Hosted GitHub Actions runtime evidence.
- Windows/macOS/AArch64/WASM runtime qualification.
- Intel NPU or distributed OpenVINO service behavior.
- Artifact signing or provenance.

## Release decision

C12 is accepted only as a bounded development-phase qualification. The project remains unsuitable for a v1.0 release recommendation.

```text
RELEASE GATE: HOLD
```
